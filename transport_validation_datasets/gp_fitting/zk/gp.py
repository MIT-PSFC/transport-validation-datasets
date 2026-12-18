"""GP fitting core of the zk method: run_gp and fit_profile.

fit_profile fits one already-cleaned, already-normalized profile slice and
returns the profile, its gradient, and their uncertainties on the target rho
grid. run_gp is the raw mkgp interface underneath it (also used by the
cleaning module for its rough reference fit).
"""

import contextlib
import io
from dataclasses import dataclass

import numpy as np
from mkgp.core.routines import GaussianProcess

from transport_validation_datasets.gp_fitting.batch_io import FitAnchors, FitBounds
from transport_validation_datasets.gp_fitting.zk.kernel import (
    HYP_START_SHORT_CORE,
    bounds_for,
    build_kernel,
    deterministic_seed,
    pinned_hyperparams,
)
from transport_validation_datasets.gp_fitting.zk.quality import (
    MONO_CHECK_RHO,
    MONO_GRAD_ERR,
    MONO_GRAD_TOL,
    MONO_MAX_PASSES,
    rise_is_data_supported,
)

# Extra optimizer attempts (beyond the first) when a fit pins a hyperparameter at its bound.
# A different random restart usually escapes the same basin.
MAX_HYP_RETRIES = 2
# Optimizer random restarts for a real fit.
# The cleaning module's rough reference fit runs fewer (only an outlier-judging reference).
NRESTARTS = 8
# Adam moves every hyperparameter ~eta decades a step,
# where mkgp's default gradient ascent steps with a gain of 1e-5.
OPTIMIZER_METHOD = "adam"
OPTIMIZER_SPARS = [1.0e-2, 0.9, 0.999]  # eta, beta1, beta2
# The ascent stops once a step changes the LML by less than this (mkgp epsilon).
OPTIMIZER_LML_TOLERANCE = 1.0e-2
# Weight of mkgp's kernel-complexity penalty in the LML (mkgp regpar).
LML_COMPLEXITY_PENALTY = 1.0
# Ascents from good starts converge in 30-60 adam steps,
# and restarts from poor ones crawl to mkgp's cap of 500 without a better LML.
# A cap of 100 found the same hyperparameters on 4 MAST slices in a third of the time.
OPTIMIZER_MAXITER = 100
# mkgp blends points closer than some value (0.005 by default) in x into one.
# A threshold far below any channel spacing turns the blending off.
MKGP_BLEND_DX = 1.0e-9
# mkgp prints this line, and nothing else, when an Adam ascent stops at OPTIMIZER_MAXITER
# before a step changes the LML by less than OPTIMIZER_LML_TOLERANCE.
# An ascent whose last allowed step also meets the tolerance prints it too.
_ADAM_CAP_MESSAGE = (
    "Maximum number of iterations performed on adaptive moment estimation search."
)


class _CapRecordingGaussianProcess(GaussianProcess):
    """mkgp GaussianProcess that records each Adam ascent it runs.

    Attributes:
        adam_runs: (stopped at the iteration cap, final LML) of each ascent, in run order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.adam_runs: list[tuple[bool, float]] = []

    def _gp_adam_optimizer(self, *args, **kwargs):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            kernel, lml = super()._gp_adam_optimizer(*args, **kwargs)
        # A predict-only fit sets _imax to 0, its ascent takes no step and is no fit
        if self._imax > 0:
            text_printed = printed.getvalue()
            stopped_at_cap = _ADAM_CAP_MESSAGE in text_printed
            self.adam_runs.append((stopped_at_cap, float(lml)))
        return kernel, lml


def _winning_ascent_capped(gp: _CapRecordingGaussianProcess) -> bool:
    """Check whether the Adam ascent that gave the fitted hyperparameters stopped at the iteration cap.

    mkgp keeps the ascent with the highest LML among its restarts
    and reports the LML at the hyperparameters of that ascent,
    so the winning ascent is the recorded one whose LML is nearest it.

    Args:
        gp: A fitted GaussianProcess from _fit_from_start.

    Returns:
        True if the winning ascent stopped at OPTIMIZER_MAXITER, False if it met the tolerance or no ascent ran.
    """
    lml_fit = gp.get_gp_lml()
    runs_finite = [(capped, lml) for capped, lml in gp.adam_runs if np.isfinite(lml)]
    if not runs_finite or lml_fit is None or not np.isfinite(lml_fit):
        return False
    lml_runs = np.array([lml for _, lml in runs_finite])
    lml_distance = np.abs(lml_runs - lml_fit)
    index_winner = int(np.argmin(lml_distance))
    return runs_finite[index_winner][0]


@dataclass
class ProfileFit:
    """One fitted profile slice, in the (possibly normalized) fit units.

    Attributes:
        fit: (n_x,) posterior mean, clipped at 0.
        std: (n_x,) predictive std, the latent std and the interpolated channel errors in quadrature.
        latent_std: (n_x,) latent std, the uncertainty of the posterior mean alone.
        grad: (n_x,) posterior derivative d/drho, 0 where fit is clipped.
        grad_std: (n_x,) latent derivative std, 0 where fit is clipped.
        hyps: Fitted [var, l1, l2, lw].
        capped: The Adam ascent of the fitted hyperparameters stopped at OPTIMIZER_MAXITER
            before a step changed the LML by less than OPTIMIZER_LML_TOLERANCE.
    """

    fit: np.ndarray
    std: np.ndarray
    latent_std: np.ndarray
    grad: np.ndarray
    grad_std: np.ndarray
    hyps: np.ndarray
    capped: bool


def run_gp(
    data_X,
    data_y,
    err_y,
    x_eval,
    fit_bounds: FitBounds,
    anchors: FitAnchors,
    pedestal_rho: float,
    hyperparams=None,
    optimize=True,
    extra_grad_bc=None,
    nrestarts=NRESTARTS,
    hyp_retries=MAX_HYP_RETRIES,
    seed_salt=0,
) -> _CapRecordingGaussianProcess | None:
    """Set up the GP with the anchors and fit it.

    With optimize=True and hyperparams=None the hyperparameters
    are tuned by mkgp's LML maximization (OPTIMIZER_METHOD),
    from HYP_START with nrestarts random restarts and once more
    from HYP_START_SHORT_CORE, keeping the higher LML.
    Otherwise the GP predicts at the given (or default start) hyperparameters with no optimization.

    The restarts are seeded from the fit's own input data (deterministic_seed),
    so the result only depends on (data_X, data_y, err_y),
    never on multiprocessing scheduling or slice processing order.
    When optimizing, a best fit that pins a hyperparameter at its bound
    (pinned_hyperparams) is retried from HYP_START with a fresh,
    differently-seeded restart set up to hyp_retries times.
    The fit with the best log marginal likelihood is kept even if every attempt stays pinned
    (an unresolvable slice should still return its least-bad fit).

    Args:
        data_X: Channel rho positions (NaN-free).
        data_y: Channel values (normalized when scale_per_slice).
        err_y: Channel errors.
        x_eval: Points to predict at.
        fit_bounds: The variable's staged bound knobs (amplitude and l1 ranges).
        anchors: The variable's anchors, normalized like data_y (FitAnchors.scaled).
        pedestal_rho: The kernel's length-scale transition center.
        hyperparams: Fixed [var, l1, l2, lw] to predict at, or None.
        optimize: Tune the hyperparameters (only when hyperparams is None).
        extra_grad_bc: (n, 3) rows appended to the grad anchors (the
            monotonic-edge virtual observations, see MONO_CHECK_RHO).
        nrestarts: Optimizer random restarts per attempt.
        hyp_retries: Extra attempts when a fit pins a hyperparameter.
        seed_salt: Offsets the deterministic restart seeds, so a caller can
            rerun the same data with a fresh, still reproducible restart draw
            (the worker's reseeded repair of a nonphysical fit).

    Returns:
        The fitted GaussianProcess with the record of its Adam ascents (_CapRecordingGaussianProcess),
        or None if every attempt failed.
    """
    kbounds = bounds_for(fit_bounds)
    xdata = np.concatenate([data_X, anchors.value[:, 0]])
    ydata = np.concatenate([data_y, anchors.value[:, 1]])
    yerr = np.concatenate([err_y, anchors.value[:, 2]])
    grad_bc = (
        anchors.grad
        if extra_grad_bc is None
        else np.vstack([anchors.grad, extra_grad_bc])
    )

    data = (xdata, ydata, yerr, grad_bc, x_eval)

    if not (optimize and hyperparams is None):
        return _fit_from_start(
            data, kbounds, pedestal_rho, hyperparams, 0, optimize=False
        )

    # The short-core start has no random restarts, so it runs once, outside the reseeded attempts.
    # A NaN LML never becomes the best, a NaN fit is no fit.
    best_gp, best_lml = None, -np.inf
    gp_short = _fit_from_start(data, kbounds, pedestal_rho, HYP_START_SHORT_CORE, 0)
    lml_short = None if gp_short is None else gp_short.get_gp_lml()
    if lml_short is not None and np.isfinite(lml_short):
        best_gp, best_lml = gp_short, lml_short
    for attempt in range(1 + hyp_retries):
        # Seed the random restarts from the fit's own inputs,
        # so the result never depends on process history (serial vs parallel workers).
        np.random.seed(
            deterministic_seed(data_X, data_y, err_y, salt=attempt + 17 * seed_salt)
        )
        gp = _fit_from_start(data, kbounds, pedestal_rho, None, nrestarts)
        if gp is None:
            continue
        lml = gp.get_gp_lml()
        if lml is not None and np.isfinite(lml) and lml > best_lml:
            best_gp, best_lml = gp, lml
        if best_gp is None:
            continue
        hyps_best = np.asarray(best_gp.get_gp_kernel().hyperparameters, dtype=float)
        if not pinned_hyperparams(hyps_best, kbounds):
            return best_gp  # converged inside the physical range, no need to retry

    return best_gp


def _fit_from_start(
    data: tuple,
    kbounds: np.ndarray,
    pedestal_rho: float,
    start: np.ndarray | None,
    nrestarts: int,
    optimize: bool = True,
) -> _CapRecordingGaussianProcess | None:
    """Build the GP at one start and run mkgp's fit from it.

    Args:
        data: (xdata, ydata, yerr, grad_bc, x_eval), the data with the anchors appended and the points to predict at.
        kbounds: (2, 4) hyperparameter bounds.
        pedestal_rho: The kernel's length-scale transition center.
        start: [var, l1, l2, lw] to start from, None for HYP_START.
        nrestarts: mkgp random restarts on top of the start.
        optimize: Tune the hyperparameters, else predict at the start.

    Returns:
        The fitted GaussianProcess, or None if mkgp raised.

    Raises:
        AttributeError: If mkgp is not the pinned 3.1.5, which has _imax.
    """
    xdata, ydata, yerr, grad_bc, x_eval = data
    gp = _CapRecordingGaussianProcess()
    kernel = build_kernel(pedestal_rho, start)
    gp.set_kernel(kernel=kernel, kbounds=kbounds, regpar=LML_COMPLEXITY_PENALTY)
    gp.set_raw_data(
        xdata=xdata,
        ydata=ydata,
        yerr=yerr,
        dxdata=grad_bc[:, 0],
        dydata=grad_bc[:, 1],
        dyerr=grad_bc[:, 2],
    )
    gp.set_conditioner(condnum=MKGP_BLEND_DX)
    gp.set_search_parameters(
        epsilon=OPTIMIZER_LML_TOLERANCE,
        method=OPTIMIZER_METHOD,
        spars=OPTIMIZER_SPARS,
        maxiter=OPTIMIZER_MAXITER,
    )
    if not optimize:
        # The public maxiter clamps to >=50, so poke _imax=0 to skip the gradient-ascent loop entirely.
        # _imax is private to mkgp 3.1.5, the version pyproject and bootstrap_remote.sh pin.
        if not hasattr(gp, "_imax"):
            raise AttributeError(
                "mkgp has no _imax, the zk worker needs the pinned mkgp 3.1.5"
            )
        gp._imax = 0
    x_eval_array = np.asarray(x_eval, dtype=float)
    try:
        # mkgp prints optimizer status to stdout, kept out of the worker logs.
        # No heteroscedastic error model (hsgp_flag), every channel is fit with its own error.
        # mkgp's error kernel smooths the errors in rho, 0.5x to 4x off where they vary channel to channel,
        # as across a C-Mod pedestal (chi2 > 4 in 12 percent of probe slices with it, 1 percent without).
        with contextlib.redirect_stdout(io.StringIO()):
            gp.GPRFit(x_eval_array, hsgp_flag=False, nrestarts=nrestarts)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    return gp


def fit_profile(
    data_X: np.ndarray,
    data_y: np.ndarray,
    err_y: np.ndarray,
    x_star: np.ndarray,
    fit_bounds: FitBounds,
    anchors: FitAnchors,
    pedestal_rho: float,
    seed_salt: int = 0,
) -> ProfileFit | None:
    """Fit one cleaned profile slice and predict on x_star.

    Expects data that already went through cleaning.clean_channels
    (NaN-free, outliers removed, normalized when scale_per_slice).
    The hyperparameters are always optimized.

    After the fit, positive posterior gradients on the edge check grid are
    suppressed by virtual zero-slope observations and a refit at fixed
    hyperparameters (see MONO_CHECK_RHO in quality.py).
    The returned hyperparameters are always the original fit's,
    since the refit runs at fixed hyperparameters.

    Args:
        data_X: Channel rho positions.
        data_y: Channel values.
        err_y: Channel errors.
        x_star: Target rho grid.
        fit_bounds: The variable's staged bound knobs.
        anchors: The variable's anchors, normalized like data_y.
        pedestal_rho: The kernel's length-scale transition center.
        seed_salt: Restart seed offset for a reseeded retry (see run_gp).

    Returns:
        The fitted slice, or None if the GP fit failed.
    """
    # Predict on x_star plus the edge check grid in one pass, so the
    # monotonicity check below reads the posterior gradient without a second
    # GPRFit. The check points are sliced off before returning.
    x_out = np.asarray(x_star, dtype=float).ravel()
    n_out = x_out.size
    x_eval = np.concatenate([x_out, MONO_CHECK_RHO])
    gp = run_gp(
        data_X,
        data_y,
        err_y,
        x_eval,
        fit_bounds,
        anchors,
        pedestal_rho,
        seed_salt=seed_salt,
    )
    if gp is None:
        return None
    hyps_out = np.asarray(gp.get_gp_kernel().hyperparameters, dtype=float)
    capped = _winning_ascent_capped(gp)

    # Monotonic-edge repair (see the MONO_CHECK_RHO block comment in
    # quality.py): pin the slope to zero wherever the fit rises on the check
    # grid and refit at the fitted hyperparameters, so the pedestal-top bump
    # flattens while everything the constraint does not touch stays put. A
    # failed refit keeps the unconstrained fit rather than losing the slice.
    mono_bc = np.empty((0, 3))
    for _ in range(MONO_MAX_PASSES):
        drv_check = np.asarray(gp.get_gp_drv_mean(), dtype=float).ravel()[n_out:]
        viol = np.isfinite(drv_check) & (drv_check > MONO_GRAD_TOL)
        new_rho = np.setdiff1d(MONO_CHECK_RHO[viol], mono_bc[:, 0])
        # Leave data-supported rises alone: constraining a genuine
        # hollow-profile flank biases the whole fit.
        new_rho = np.array(
            [r for r in new_rho if not rise_is_data_supported(data_X, data_y, err_y, r)]
        )
        if new_rho.size == 0:
            break
        new_rows = np.column_stack(
            [new_rho, np.zeros_like(new_rho), np.full_like(new_rho, MONO_GRAD_ERR)]
        )
        mono_bc = np.vstack([mono_bc, new_rows])
        gp_mono = run_gp(
            data_X,
            data_y,
            err_y,
            x_eval,
            fit_bounds,
            anchors,
            pedestal_rho,
            hyperparams=hyps_out,
            optimize=False,
            extra_grad_bc=mono_bc,
        )
        if gp_mono is None:
            break
        gp = gp_mono

    # The Gaussian posterior mean can dip below 0 past the separatrix, where the anchors pull it to zero,
    # so it is clipped at 0 (the band reads as truncated there too)
    mean = np.asarray(gp.get_gp_mean(), dtype=float).ravel()[:n_out]
    fit = np.maximum(mean, 0.0)
    # The latent variances can come out a round-off below 0 where a hard anchor pins the fit,
    # as the slope at the axis, so they are clipped at 0 before the square root
    latent_covariance_eval = gp.get_gp_variance(noise_flag=False)
    latent_covariance = np.asarray(latent_covariance_eval, dtype=float)
    latent_variance = np.diagonal(latent_covariance)[:n_out]
    latent_variance_clipped = np.maximum(latent_variance, 0.0)
    latent_std = np.sqrt(latent_variance_clipped)
    # Predictive std: the latent std and the channel errors (interpolated in rho, flat past the ends) in quadrature,
    # since the latent band alone is too tight under few, high-error channels,
    # and mkgp's own noise term is one RMS over every error (3-10x the C-Mod edge Te errors).
    # The derivative std stays latent, the gradient is never observed.
    order = np.argsort(data_X)
    noise = np.interp(x_out, data_X[order], err_y[order])
    std = np.sqrt(latent_std**2 + noise**2)
    # The gradient of the clipped profile, 0 wherever the clip holds the mean at 0, and its std with it.
    # The unclipped mean climbs back up from its dip to the anchors,
    # and that rise would otherwise show as a positive gradient under a flat zero profile.
    grad_mean = np.asarray(gp.get_gp_drv_mean(), dtype=float).ravel()[:n_out]
    grad = np.where(mean > 0.0, grad_mean, 0.0)
    grad_covariance_eval = gp.get_gp_drv_variance(noise_flag=False)
    grad_covariance = np.asarray(grad_covariance_eval, dtype=float)
    grad_variance = np.diagonal(grad_covariance)[:n_out]
    grad_variance_clipped = np.maximum(grad_variance, 0.0)
    grad_std_latent = np.sqrt(grad_variance_clipped)
    grad_std = np.where(mean > 0.0, grad_std_latent, 0.0)
    return ProfileFit(
        fit=fit,
        std=std,
        latent_std=latent_std,
        grad=grad,
        grad_std=grad_std,
        hyps=hyps_out,
        capped=capped,
    )
