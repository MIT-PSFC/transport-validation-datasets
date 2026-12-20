"""Minimal physics sanity, radial coverage, and flux-function screens for fit staging.

clean_fit_rows runs once per shot on raw Thomson samples (skipped for prefit_profiles):
1. Drop readings outside 0 <= rho_tor_norm <= MAX_FIT_RHO_TOR_NORM (1.1).
2. Drop non-positive or degenerate readings (y <= MIN_READING_VALUE, err <= MIN_READING_ERROR,
   or err > MAX_RELATIVE_ERROR * y), dropping both Te and ne of any flagged channel
   (drop_in_both) since Thomson measures both from one spectrum.
3. Apply the universal physical minimum relative error floor (MIN_RELATIVE_ERROR_FLOOR = 2%).

drop_poor_coverage_rows then empties any staged slice lacking core coverage
(rho_min > 0.10), edge coverage (rho_max < 0.80), or spanning an interior gap
larger than MAX_INTERIOR_GAP_RHO_TOR_NORM (0.30).

low_side_channels and drop_non_flux_function_slices support two-branch chords (MAST),
dropping slices where inboard and outboard branches disagree systematically across
rho_tor_norm in [0.15, 0.80] by more than MAX_BRANCH_DISAGREEMENT_CORE of the core value.
"""

from dataclasses import replace

import numpy as np
from loguru import logger

from transport_validation_datasets.gp_fitting.batch_io import ShotFitInput

# Minimal physics sanity limits on staged Thomson readings (in fit units: Te [keV], ne [1e20 m^-3]).
MAX_FIT_RHO_TOR_NORM = 1.1
MIN_READING_VALUE = 1e-3
MIN_READING_ERROR = 1e-3
MAX_RELATIVE_ERROR = 1.0
MIN_RELATIVE_ERROR_FLOOR = 0.02

# Radial coverage gates applied to staged slices.
CORE_COVERAGE_RHO_TOR_NORM = 0.10
EDGE_COVERAGE_RHO_TOR_NORM = 0.80
MAX_INTERIOR_GAP_RHO_TOR_NORM = 0.30
_INTERIOR_GAP_RHO_MAX = 1.05

# MAST flux-function check: drop entire slice if median inboard-vs-outboard bin disagreement
# across rho in [0.15, 0.80] exceeds this fraction of the core value in either Te or ne.
MAX_BRANCH_DISAGREEMENT_CORE = 0.20
_BRANCH_BIN_EDGES = np.linspace(0.15, 0.80, 6)
_BRANCH_MIN_POINTS_PER_BIN = 2
_BRANCH_MIN_OVERLAP_BINS = 2


def drop_in_both(
    te_y: np.ndarray, ne_y: np.ndarray, te_dropped: np.ndarray, ne_dropped: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Drop both readings of every channel a screen dropped in either Te or ne.

    Thomson scattering measures Te and ne together from one laser-pulse spectrum,
    so an invalid reading in one variable condemns the paired reading in the same sample.

    Args:
        te_y: (n_t, n_ch) Te readings.
        ne_y: (n_t, n_ch) ne readings.
        te_dropped: (n_t, n_ch) mask of Te readings flagged by a screen.
        ne_dropped: (n_t, n_ch) mask of ne readings flagged by a screen.

    Returns:
        (te_y, ne_y, n_te_taken, n_ne_taken): readings with every flagged channel NaN in both,
        and how many readings of each variable the other variable's drops took along.
    """
    channel_dropped = te_dropped | ne_dropped
    te_taken = ne_dropped & ~te_dropped & np.isfinite(te_y)
    ne_taken = te_dropped & ~ne_dropped & np.isfinite(ne_y)
    te_y_out = np.where(channel_dropped, np.nan, te_y)
    ne_y_out = np.where(channel_dropped, np.nan, ne_y)
    return te_y_out, ne_y_out, int(te_taken.sum()), int(ne_taken.sum())


def clean_fit_rows(fit_input: ShotFitInput, shot: int) -> ShotFitInput:
    """Apply minimal physics sanity cuts and the 2% relative error floor to raw Thomson rows.

    Only channels that are explicitly present and invalid in one variable
    (non-positive value, degenerate error <= 1e-4, or error > value)
    trigger coupled rejection in the other variable
    Channels already masked as NaN in both value and errorleave the paired variable untouched.
    (such as a known hardware-faulty single-variable channel)

    Args:
        fit_input: The shot's per-sample fit input, as prepare_fit_input built it.
        shot: Shot number, for the log line.

    Returns:
        Sanitized fit input with invalid readings set to NaN and errors floored at 2% relative.
    """
    x = np.asarray(fit_input.x, dtype=float)
    te_y = np.asarray(fit_input.te_y, dtype=float)
    te_err = np.asarray(fit_input.te_err, dtype=float)
    ne_y = np.asarray(fit_input.ne_y, dtype=float)
    ne_err = np.asarray(fit_input.ne_err, dtype=float)

    with np.errstate(invalid="ignore"):
        in_range = np.isfinite(x) & (x >= 0.0) & (x <= MAX_FIT_RHO_TOR_NORM)
        x_out = np.where(in_range, x, np.nan)

        te_present = np.isfinite(te_y) | np.isfinite(te_err)
        ne_present = np.isfinite(ne_y) | np.isfinite(ne_err)

        te_bad = te_present & (
            ~np.isfinite(te_y)
            | ~np.isfinite(te_err)
            | (te_y <= MIN_READING_VALUE)
            | (te_err <= MIN_READING_ERROR)
            | (te_err > MAX_RELATIVE_ERROR * te_y)
        )
        ne_bad = ne_present & (
            ~np.isfinite(ne_y)
            | ~np.isfinite(ne_err)
            | (ne_y <= MIN_READING_VALUE)
            | (ne_err <= MIN_READING_ERROR)
            | (ne_err > MAX_RELATIVE_ERROR * ne_y)
        )

    te_y_out, ne_y_out, n_te_taken, n_ne_taken = drop_in_both(
        te_y, ne_y, te_bad, ne_bad
    )
    te_y_out = np.where(in_range, te_y_out, np.nan)
    ne_y_out = np.where(in_range, ne_y_out, np.nan)

    with np.errstate(invalid="ignore"):
        te_err_out = np.where(
            np.isfinite(te_y_out),
            np.maximum(te_err, MIN_RELATIVE_ERROR_FLOOR * te_y_out),
            np.nan,
        )
        ne_err_out = np.where(
            np.isfinite(ne_y_out),
            np.maximum(ne_err, MIN_RELATIVE_ERROR_FLOOR * ne_y_out),
            np.nan,
        )

    if te_bad.any() or ne_bad.any():
        logger.info(
            f"Shot {shot}: sanity screen dropped {int(te_bad.sum())} te and {int(ne_bad.sum())} ne "
            f"invalid readings (taking {n_te_taken} te and {n_ne_taken} ne paired readings along)"
        )
    return replace(
        fit_input,
        x=x_out,
        te_y=te_y_out,
        te_err=te_err_out,
        ne_y=ne_y_out,
        ne_err=ne_err_out,
    )


def drop_rows_without_core(
    fit_input: ShotFitInput, shot: int, core_coverage_rho_tor_norm: float
) -> ShotFitInput:
    """Empty every row of a variable whose valid channels all sit outside core_coverage_rho_tor_norm.

    Args:
        fit_input: The shot's fit input as it is staged, after the windows.
        shot: Shot number, for the log line.
        core_coverage_rho_tor_norm: Largest rho_tor_norm of a row's innermost channel.

    Returns:
        The fit input with those rows NaN in te_y or ne_y.
    """
    emptied = {}
    counts = {}
    for var in ("te", "ne"):
        y_rows = np.array(getattr(fit_input, f"{var}_y"), dtype=float)
        err_rows = getattr(fit_input, f"{var}_err")
        valid = np.isfinite(fit_input.x) & np.isfinite(y_rows) & np.isfinite(err_rows)
        x_valid = np.where(valid, fit_input.x, np.inf)
        innermost = x_valid.min(axis=1)
        uncovered = valid.any(axis=1) & (innermost > core_coverage_rho_tor_norm)
        y_rows[uncovered] = np.nan
        emptied[f"{var}_y"] = y_rows
        counts[var] = int(uncovered.sum())
    if any(counts.values()):
        logger.info(
            f"Shot {shot}: no channel inside rho_tor_norm {core_coverage_rho_tor_norm} "
            f"in {counts['te']} te and {counts['ne']} ne rows, not fitting them"
        )
    return replace(fit_input, **emptied)


def drop_poor_coverage_rows(
    fit_input: ShotFitInput,
    shot: int,
    core_coverage_rho_tor_norm: float = CORE_COVERAGE_RHO_TOR_NORM,
    edge_coverage_rho_tor_norm: float = EDGE_COVERAGE_RHO_TOR_NORM,
    max_interior_gap: float = MAX_INTERIOR_GAP_RHO_TOR_NORM,
) -> ShotFitInput:
    """Empty any row of Te or ne lacking core/edge coverage or spanning too wide an interior gap.

    Args:
        fit_input: The shot's staged fit input, after windows.
        shot: Shot number, for the log line.
        core_coverage_rho_tor_norm: Maximum allowed innermost channel rho_tor_norm.
        edge_coverage_rho_tor_norm: Minimum required outermost channel rho_tor_norm.
        max_interior_gap: Maximum allowed gap between adjacent sorted channels inside rho <= 1.05.

    Returns:
        The fit input with poor-coverage rows set to NaN in te_y or ne_y.
    """
    emptied = {}
    counts = {}
    for var in ("te", "ne"):
        y_rows = np.array(getattr(fit_input, f"{var}_y"), dtype=float)
        err_rows = getattr(fit_input, f"{var}_err")
        n_dropped = 0
        for row in range(y_rows.shape[0]):
            valid = (
                np.isfinite(fit_input.x[row])
                & np.isfinite(y_rows[row])
                & np.isfinite(err_rows[row])
            )
            if not valid.any():
                continue
            xs = np.sort(fit_input.x[row, valid])
            xs_in = xs[xs <= _INTERIOR_GAP_RHO_MAX]
            if (
                xs_in.size < 2
                or float(xs_in[0]) > core_coverage_rho_tor_norm
                or float(xs_in[-1]) < edge_coverage_rho_tor_norm
                or float(np.max(np.diff(xs_in))) > max_interior_gap
            ):
                y_rows[row] = np.nan
                n_dropped += 1
        emptied[f"{var}_y"] = y_rows
        counts[var] = n_dropped
    if any(counts.values()):
        logger.info(
            f"Shot {shot}: radial coverage gate (rho_min<={core_coverage_rho_tor_norm:g}, "
            f"rho_max>={edge_coverage_rho_tor_norm:g}, gap<={max_interior_gap:g}) "
            f"skipped {counts['te']} te and {counts['ne']} ne rows"
        )
    return replace(fit_input, **emptied)


def low_side_channels(
    rho_tor_norm: np.ndarray, chord_position: np.ndarray
) -> np.ndarray:
    """Mark the channels on the low side of the chord's crossing of the axis, slice by slice.

    The branches split at the channel of lowest rho_tor_norm,
    where the chord passes closest to the magnetic axis of the reconstruction.

    Args:
        rho_tor_norm: (n_t, n_ch) channel positions, NaN where unmapped.
        chord_position: (n_t, n_ch) channel positions along the chord [m].

    Returns:
        (n_t, n_ch) mask of the low-side channels, False in slices with no mapped channel.
    """
    mapped = np.isfinite(rho_tor_norm).any(axis=1)
    rho_filled = np.where(np.isfinite(rho_tor_norm), rho_tor_norm, np.inf)
    i_axis = np.argmin(rho_filled, axis=1)
    position_axis = np.take_along_axis(chord_position, i_axis[:, None], axis=1)
    return mapped[:, None] & (chord_position < position_axis)


def branch_disagreement_core_frac(
    x: np.ndarray, y: np.ndarray, err: np.ndarray, low_side: np.ndarray
) -> float:
    """Compute robust two-branch disagreement across rho in [0.15, 0.80] normalized by core value

    Bins [0.15, 0.80] into 5 bins of width 0.13.
    In each bin with at least _BRANCH_MIN_POINTS_PER_BIN valid channels on both branches,
    computes |median(y_low) - median(y_high)| / y_core and returns the median across bins.
    Using per-bin medians prevents isolated outlier channels from triggering rejection.

    Args:
        x: (n_ch,) channel rho_tor_norm positions for one slice.
        y: (n_ch,) channel values in fit units.
        err: (n_ch,) channel errors in fit units.
        low_side: (n_ch,) boolean mask marking one branch (low_side_channels).

    Returns:
        Median normalized branch disagreement, or NaN if fewer than 2 bins overlap.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    err = np.asarray(err, dtype=float)
    low = np.asarray(low_side, dtype=bool)
    with np.errstate(invalid="ignore"):
        ok = (
            np.isfinite(x)
            & np.isfinite(y)
            & np.isfinite(err)
            & (x >= 0.0)
            & (x <= MAX_FIT_RHO_TOR_NORM)
            & (y > MIN_READING_VALUE)
            & (err > MIN_READING_ERROR)
            & (err <= MAX_RELATIVE_ERROR * y)
        )
    if int(ok.sum()) < 10:
        return float(np.nan)
    core_vals = y[ok & (x <= 0.30)]
    core_scale = (
        float(np.median(core_vals))
        if core_vals.size >= 3
        else float(np.percentile(y[ok], 85))
    )
    if not np.isfinite(core_scale) or core_scale <= 1e-6:
        return float(np.nan)
    inb = ok & low
    outb = ok & ~low
    diffs = []
    for lo, hi in zip(_BRANCH_BIN_EDGES[:-1], _BRANCH_BIN_EDGES[1:]):
        mi = inb & (x >= lo) & (x < hi)
        mo = outb & (x >= lo) & (x < hi)
        if (
            int(mi.sum()) >= _BRANCH_MIN_POINTS_PER_BIN
            and int(mo.sum()) >= _BRANCH_MIN_POINTS_PER_BIN
        ):
            diffs.append(
                abs(float(np.median(y[mi])) - float(np.median(y[mo]))) / core_scale
            )
    if len(diffs) < _BRANCH_MIN_OVERLAP_BINS:
        return float(np.nan)
    return float(np.median(diffs))


def drop_non_flux_function_slices(
    rho_tor_norm: np.ndarray,
    te_y: np.ndarray,
    te_err: np.ndarray,
    ne_y: np.ndarray,
    ne_err: np.ndarray,
    low_side: np.ndarray,
    shot: int,
    max_branch_diff: float = MAX_BRANCH_DISAGREEMENT_CORE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Drop entire slices where either Te or ne disagrees systematically across the two chord branches.

    Strictly causal (judges each slice independently). Used on MAST where inboard and
    outboard branches can diverge strongly during ramp-up or equilibrium misalignment.

    Args:
        rho_tor_norm: (n_t, n_ch) channel rho_tor_norm positions.
        te_y: (n_t, n_ch) Te readings in fit units.
        te_err: (n_t, n_ch) Te errors in fit units.
        ne_y: (n_t, n_ch) ne readings in fit units.
        ne_err: (n_t, n_ch) ne errors in fit units.
        low_side: (n_t, n_ch) boolean mask of one branch (low_side_channels).
        shot: Shot number, for the log line.
        max_branch_diff: Maximum allowed median branch disagreement as a fraction of y_core.

    Returns:
        (te_y_out, te_err_out, ne_y_out, ne_err_out) with rejected slices set to NaN
        in both values and errors.
    """
    te_out = np.array(te_y, dtype=float)
    te_err_out = np.array(te_err, dtype=float)
    ne_out = np.array(ne_y, dtype=float)
    ne_err_out = np.array(ne_err, dtype=float)
    n_dropped = 0
    for row in range(te_out.shape[0]):
        d_te = branch_disagreement_core_frac(
            rho_tor_norm[row], te_out[row], te_err_out[row], low_side[row]
        )
        d_ne = branch_disagreement_core_frac(
            rho_tor_norm[row], ne_out[row], ne_err_out[row], low_side[row]
        )
        if (np.isfinite(d_te) and d_te > max_branch_diff) or (
            np.isfinite(d_ne) and d_ne > max_branch_diff
        ):
            te_out[row] = np.nan
            te_err_out[row] = np.nan
            ne_out[row] = np.nan
            ne_err_out[row] = np.nan
            n_dropped += 1
    if n_dropped:
        logger.info(
            f"Shot {shot}: dropped {n_dropped} non-flux-function slice(s) "
            f"(branch disagreement > {max_branch_diff:g}x core)"
        )
    return te_out, te_err_out, ne_out, ne_err_out
