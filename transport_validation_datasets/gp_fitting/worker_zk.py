"""GP profile fitting with mkgp (Gibbs kernel, tanh-warped length scale).

Each (shot, time slice) is fit independently, Te and ne each on their own,
with the kernel's length-scale transition at the configured pedestal location.
Each variable's fit runs the cleaning pipeline (cleaning.py),
the GP fit with edge boundary conditions and monotonic-edge repair (gp.py),
and the nonphysical-fit checks with up to four repairs (quality.py, see _fit_variable).

Runs standalone on the cluster like so:
`python -m transport_validation_datasets.gp_fitting.worker_zk input.npz output.npz --num-workers N`

Ships to the cluster with the worker, must adhere to import rules in gp_fitting/__init__.py.
"""

import os
import traceback
from dataclasses import replace
from functools import partial

# Limit BLAS threads before numpy loads so slice-level multiprocessing
# (fit_batch num_workers) does not oversubscribe cores
# mkgp is single-threaded, so one thread per worker is right.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from transport_validation_datasets.gp_fitting.batch_io import (  # noqa: E402
    STATUS_CULLED,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_REPAIRED,
    STATUS_SKIPPED,
    FitAnchors,
    FitBatch,
    FitBounds,
    ShotFitOutput,
)
from transport_validation_datasets.gp_fitting.worker_base import (  # noqa: E402
    SliceResult,
    SliceTask,
    VariableFit,
    map_slices,
    run_worker_cli,
)
from transport_validation_datasets.gp_fitting.zk.cleaning import (  # noqa: E402
    clean_channels,
)
from transport_validation_datasets.gp_fitting.zk.gp import (  # noqa: E402
    fit_profile,
)
from transport_validation_datasets.gp_fitting.zk.quality import (  # noqa: E402
    REPAIR_HALFWIDTH,
    fit_ignores_data,
    nonphysical_peak,
)

# The method's own name for its fit, in the description of every fitted profile
FIT_DESCRIPTION = "Nonstationary Gibbs Kernel"

# Columns of the hyps diagnostic arrays in this method's outputs.
# var is the kernel amplitude in the units mkgp fits in:
# the values and the value anchors less their mean, divided by their largest deviation from it.
# It is not comparable between slices whose means differ.
HYP_NAMES = ("var", "l1", "l2", "lw")

# Core length-scale floor of the smooth-rescue attempt (see _fit_variable).
# High enough to force the optimizer out of a short-l1 basin.
# The attempt is skipped when the variable's l1_max (FitBounds) leaves no range above it.
SMOOTH_RESCUE_L1_MIN = 0.6

# Amplitude floor of the amplitude-rescue attempt (see _fit_variable).
# mkgp fits the values less their mean, divided by their largest deviation from it,
# so a prior amplitude of 1 matches their scale.
# Collapsed C-Mod Te fits sat at var ~0.3 against ~3 for healthy ones.
AMPLITUDE_RESCUE_VAR_MIN = 1.0


def _no_fit(status: int) -> VariableFit:
    """Build the all-None VariableFit for a slice that produced no fit.

    Args:
        status: STATUS_* code explaining why.

    Returns:
        VariableFit with every array None.
    """
    return VariableFit(
        fit=None,
        std=None,
        latent_std=None,
        grad=None,
        grad_std=None,
        hyps=None,
        status=status,
    )


def _attempt_fit(
    cleaned,
    x_star,
    min_points,
    bounds,
    pedestal_rho,
    seed_salt=0,
):
    """Fit and rescale one variable of one slice from its cleaned channels, once.

    Args:
        cleaned: clean_channels' result under these bounds, None when cleaning left nothing.
        x_star: Target rho grid.
        min_points: Minimum channels left after cleaning to fit.
        bounds: The variable's staged bound knobs.
        pedestal_rho: The kernel's length-scale transition center.
        seed_salt: Restart seed offset for a reseeded retry (see run_gp).

    Returns:
        The fit in the data's own units with status STATUS_OK, or None when
        cleaning left fewer than min_points channels, the GP fit failed,
        or any of its arrays holds a non-finite value.
        Negative slopes are physical and kept.
        The gradient is 0 only where the fit is clipped at 0 (see fit_profile).
    """
    if cleaned is None:
        return None
    cx, cy, cerr, scale, scaled_anchors = cleaned
    # The leave-one-out removal can drop up to 30 percent of the channels
    if cx.size < min_points:
        return None
    pf = fit_profile(
        cx, cy, cerr, x_star, bounds, scaled_anchors, pedestal_rho, seed_salt=seed_salt
    )
    if pf is None:
        return None
    arrays = (pf.fit, pf.std, pf.latent_std, pf.grad, pf.grad_std)
    if not all(np.isfinite(array).all() for array in arrays):
        return None
    return VariableFit(
        fit=pf.fit * scale,
        std=pf.std * scale,
        latent_std=pf.latent_std * scale,
        grad=pf.grad * scale,
        grad_std=pf.grad_std * scale,
        hyps=pf.hyps,
        status=STATUS_OK,
        capped=pf.capped,
    )


def _fit_problems(y_out, x_star, cleaned):
    """Run the nonphysical-fit checks on one fitted slice.

    The fit is judged against the channels it was fit to.
    Channels dropped by the leave-one-out screen are left out,
    so an outlier the fit rightly ignores cannot flag it.

    Args:
        y_out: Fitted profile in the data's own units.
        x_star: rho grid of the fit.
        cleaned: Result of clean_channels the fit was made from.

    Returns:
        (peak_rho, biased): the nonphysical peak location or None, and whether
        the fit ignores its innermost cleaned channels (only checked when there is no
        peak - a peak's repair comes first).
    """
    x_cleaned, y_cleaned_scaled, err_cleaned_scaled, scale, _ = cleaned
    y_cleaned = y_cleaned_scaled * scale
    err_cleaned = err_cleaned_scaled * scale
    peak = nonphysical_peak(y_out, x_star, x_cleaned, y_cleaned, err_cleaned)
    biased = peak is None and fit_ignores_data(
        x_cleaned, y_cleaned, err_cleaned, x_star, y_out
    )
    return peak, biased


def _fit_variable(
    x: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    x_star: np.ndarray,
    min_points: int,
    scale_per_slice: bool,
    bounds: FitBounds,
    anchors: FitAnchors,
    pedestal_rho: float,
) -> VariableFit:
    """Fit one variable of one time slice, with up to four repairs.

    1: Fit the variable.
    2: If nonphysical or failed, retry from a fresh restart seed
    (repair a: a borderline slice sits between two near-equal LML basins and the input-hashed seed picks one,
    so a different, still deterministic draw can land the healthy basin).
    3: If still nonphysical, retry with the core length scale floored at SMOOTH_RESCUE_L1_MIN
    (repair b: the LML can prefer a short-l1 basin that explains mid-profile wiggles
    by sacrificing the innermost channel cluster,
    and the floor forces the smooth basin, which the checks then judge like any other fit).
    Skipped when the variable's l1 range does not reach above the floor.
    4: If still nonphysical, retry with the amplitude floored at AMPLITUDE_RESCUE_VAR_MIN
    (repair c: the LML can prefer a small amplitude that treats a sparse, noisy core as noise
    and leaves the fit far below it,
    and the floor forces an amplitude on the scale of the data).
    5: If still nonphysical with a peak over droppable channels, refit without them
    (repair d: a stray point or a miscalibrated block).
    6: A peak where there is no data to drop is extrapolation ringing,
    and a biased fit with no peak has no channel subset that repairs it. Both get culled.

    Args:
        x: Channel rho positions.
        y: Channel values, NaN where invalid.
        err: Channel errors.
        x_star: Target rho grid.
        min_points: Minimum valid channels to attempt a fit.
        scale_per_slice: Normalize by the cleaned slice max before fitting.
        bounds: The variable's staged bound knobs.
        anchors: The variable's anchors, in the data's own units.
        pedestal_rho: The kernel's length-scale transition center.

    Returns:
        The variable's fit with its STATUS_* code,
        the arrays None for skipped, failed, and culled slices.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    err = np.asarray(err, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(err)
    if int(valid.sum()) < min_points:
        return _no_fit(STATUS_SKIPPED)

    # The attempt ladder: as staged, then a fresh restart draw (repair a),
    # then the smooth basin (repair b), then the amplitude floor (repair c).
    # The first clean fit returns, and the last flagged fit feeds the channel-drop repair below.
    attempts = [(0, bounds), (1, bounds)]
    if bounds.l1_min < SMOOTH_RESCUE_L1_MIN < bounds.l1_max:
        attempts.append((1, replace(bounds, l1_min=SMOOTH_RESCUE_L1_MIN)))
    if bounds.var_min < AMPLITUDE_RESCUE_VAR_MIN:
        attempts.append((1, replace(bounds, var_min=AMPLITUDE_RESCUE_VAR_MIN)))

    last_flagged = None
    # Cleaning reads the bounds but not the seed, so each distinct bounds is cleaned once
    cleaned_by_bounds = {}
    for n_attempt, (seed_salt, attempt_bounds) in enumerate(attempts):
        if attempt_bounds not in cleaned_by_bounds:
            cleaned_by_bounds[attempt_bounds] = clean_channels(
                x, y, err, attempt_bounds, anchors, pedestal_rho, scale_per_slice
            )
        cleaned = cleaned_by_bounds[attempt_bounds]
        result = _attempt_fit(
            cleaned,
            x_star,
            min_points,
            attempt_bounds,
            pedestal_rho,
            seed_salt=seed_salt,
        )
        if result is None:
            continue
        peak, biased = _fit_problems(result.fit, x_star, cleaned)
        if peak is None and not biased:
            status = STATUS_OK if n_attempt == 0 else STATUS_REPAIRED
            return replace(result, status=status)
        last_flagged = (peak, biased)

    if last_flagged is None:
        return _no_fit(STATUS_FAILED)
    peak, biased = last_flagged

    # Repair d: drop the channels under the nonphysical peak and refit once.
    if peak is None:
        return _no_fit(STATUS_CULLED)
    drop = valid & (np.abs(x - peak) <= REPAIR_HALFWIDTH)
    if not drop.any():
        return _no_fit(STATUS_CULLED)
    y = np.where(drop, np.nan, y)
    still_valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(err)
    if int(still_valid.sum()) < min_points:
        return _no_fit(STATUS_CULLED)
    cleaned = clean_channels(x, y, err, bounds, anchors, pedestal_rho, scale_per_slice)
    result = _attempt_fit(cleaned, x_star, min_points, bounds, pedestal_rho)
    if result is None:
        return _no_fit(STATUS_CULLED)
    peak, biased = _fit_problems(result.fit, x_star, cleaned)
    if peak is not None or biased:
        return _no_fit(STATUS_CULLED)
    return replace(result, status=STATUS_REPAIRED)


def _fit_slice(task: SliceTask, guarded: bool) -> SliceResult:
    """Fit Te and ne for one (shot, time slice), independently.

    Args:
        task: The slice's channel data and fit settings.
        guarded: Mark a variable whose fit raises as STATUS_FAILED, instead of raising (_fit_task_variable).

    Returns:
        Both variables' fits for the slice.
    """
    te = _fit_task_variable(task, "te", guarded)
    ne = _fit_task_variable(task, "ne", guarded)
    return SliceResult(shot=task.shot, i_time=task.i_time, te=te, ne=ne)


def _fit_task_variable(task: SliceTask, var: str, guarded: bool) -> VariableFit:
    """Fit one variable of a slice.

    Args:
        task: The slice's channel data and fit settings.
        var: "te" or "ne".
        guarded: Turn an exception into STATUS_FAILED with the traceback printed.

    Returns:
        The variable's fit.
    """
    fit_args = (
        task.x,
        getattr(task, f"{var}_y"),
        getattr(task, f"{var}_err"),
        task.x_star,
        task.min_points,
        task.scale_per_slice,
        getattr(task, f"{var}_bounds"),
        getattr(task, f"{var}_anchors"),
        task.pedestal_rho_tor_norm,
    )
    if not guarded:
        return _fit_variable(*fit_args)
    try:
        return _fit_variable(*fit_args)
    except Exception:
        print(
            f"[fit_worker] WARNING shot {task.shot} slice {task.i_time} {var} fit raised, "
            f"marking it failed:\n{traceback.format_exc()}",
            flush=True,
        )
        return _no_fit(STATUS_FAILED)


def fit_batch(batch: FitBatch, num_workers: int = 1) -> dict[int, ShotFitOutput]:
    """Fit every (shot, time slice) in the batch with the mkgp method.

    Hyperparameters are optimized for each individual slice, since plasma
    conditions (and thus profile shapes) change over the course of a shot.
    Slices are fit serially (num_workers <= 1) or across worker processes.
    mkgp fits are single-threaded,
    so parallelism comes only from the slice-level pool (BLAS threads are pinned at module top).
    In a pool a variable whose fit raises is marked STATUS_FAILED,
    since the pool would re-raise the error and lose every other slice's fit.
    A serial run, the local one, raises where the error happened, so a debugger stops there.

    Args:
        batch: Staged batch inputs.
        num_workers: Slice-level worker processes.

    Returns:
        Fitted profiles keyed by shot number.
    """
    fit_slice = partial(_fit_slice, guarded=num_workers > 1)
    return map_slices(fit_slice, batch, num_workers=num_workers)


def main(argv: list[str] | None = None):
    """Run the mkgp worker CLI: input.npz output.npz --num-workers N.

    Args:
        argv: Command-line arguments, None uses sys.argv.
    """
    run_worker_cli(fit_batch, prog="worker_zk", argv=argv)


if __name__ == "__main__":
    main()
