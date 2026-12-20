"""GP profile fitting worker for the zk method (monotonic mtanh + Student-t log-ratio GP).

Each (shot, time slice) is fit independently, Te and ne each on their own,
using a Cauchy-robust monotonic mtanh physical mean plus an even Matern-5/2
Student-t GP residual in shifted log-ratio space with rho > 1 zero-value and
zero-gradient boundary anchors.

Runs standalone on the cluster like so:
`python -m transport_validation_datasets.gp_fitting.worker_zk input.npz output.npz --num-workers N`

Ships to the cluster with the worker, must adhere to import rules in gp_fitting/__init__.py.
"""

import os
import traceback
from functools import partial

# Limit BLAS threads before numpy loads so slice-level multiprocessing
# (fit_batch num_workers) does not oversubscribe cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from transport_validation_datasets.gp_fitting.batch_io import (  # noqa: E402
    STATUS_CULLED,
    STATUS_FAILED,
    STATUS_OK,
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
from transport_validation_datasets.gp_fitting.zk.gp import (  # noqa: E402
    HYP_NAMES,
    fit_profile,
)

# The method's own name for its fit, in the description of every fitted profile
FIT_DESCRIPTION = "Monotonic mtanh + Student-t Log-Ratio GP (Even Matern-5/2)"

# Re-exported so workflow.py reads it off the worker module
__all__ = ["FIT_DESCRIPTION", "HYP_NAMES", "fit_batch", "main"]

# Minimum effective Student-t inlier count required to accept a fitted slice.
MIN_EFFECTIVE_INLIERS = 5.0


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


def _fit_variable(
    x: np.ndarray,
    y: np.ndarray,
    err: np.ndarray,
    x_star: np.ndarray,
    min_points: int,
    bounds: FitBounds,
    anchors: FitAnchors,
    pedestal_rho_tor_norm: float = 1.0,
) -> VariableFit:
    """Fit one variable of one time slice.

    Args:
        x: Channel rho_tor_norm positions.
        y: Channel values, NaN where invalid.
        err: Channel errors.
        x_star: Target rho_tor_norm grid.
        min_points: Minimum valid positive channels required to fit.
        bounds: The variable's staged bound knobs (l1_min and l1_max bound residual length scale).
        anchors: The variable's boundary anchors, in fit units.
        pedestal_rho_tor_norm: Nominal pedestal/separatrix location used to seed mtanh x_ped.

    Returns:
        The variable's fit with its STATUS_* code.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    err = np.asarray(err, dtype=float)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(err)
            & (x >= 0.0)
            & (y > 0.0)
            & (err > 0.0)
        )
    if int(valid.sum()) < min_points:
        return _no_fit(STATUS_SKIPPED)

    pf = fit_profile(
        x[valid],
        y[valid],
        err[valid],
        x_star,
        bounds,
        anchors,
        pedestal_rho_tor_norm=pedestal_rho_tor_norm,
    )
    if pf is None:
        return _no_fit(STATUS_FAILED)
    arrays = (pf.fit, pf.std, pf.latent_std, pf.grad, pf.grad_std)
    if not all(np.isfinite(array).all() for array in arrays):
        return _no_fit(STATUS_FAILED)
    if pf.n_eff < min(MIN_EFFECTIVE_INLIERS, 0.8 * float(min_points)):
        return _no_fit(STATUS_CULLED)
    return VariableFit(
        fit=pf.fit,
        std=pf.std,
        latent_std=pf.latent_std,
        grad=pf.grad,
        grad_std=pf.grad_std,
        hyps=pf.hyps,
        status=STATUS_OK,
    )


def _fit_slice(task: SliceTask, guarded: bool) -> SliceResult:
    """Fit Te and ne for one (shot, time slice), independently.

    Args:
        task: The slice's channel data and fit settings.
        guarded: Mark a variable whose fit raises as STATUS_FAILED, instead of raising.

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
    """Fit every (shot, time slice) in the batch with the zk Student-t GP method.

    Args:
        batch: Staged batch inputs.
        num_workers: Slice-level worker processes.

    Returns:
        Fitted profiles keyed by shot number.
    """
    fit_slice = partial(_fit_slice, guarded=num_workers > 1)
    return map_slices(fit_slice, batch, num_workers=num_workers)


def main(argv: list[str] | None = None):
    """Run the zk worker CLI: input.npz output.npz --num-workers N.

    Args:
        argv: Command-line arguments, None uses sys.argv.
    """
    run_worker_cli(fit_batch, prog="worker_zk", argv=argv)


if __name__ == "__main__":
    main()
