"""Tests for the minimal physics sanity, radial coverage, and flux-function screens in cleaning.py."""

import numpy as np

from transport_validation_datasets.cleaning import (
    branch_disagreement_core_frac,
    clean_fit_rows,
    drop_non_flux_function_slices,
    drop_poor_coverage_rows,
    low_side_channels,
)
from transport_validation_datasets.gp_fitting.batch_io import ShotFitInput


def two_branch_slice(inboard_offset: float = 0.0, n_outboard: int = 60):
    """One slice of a midplane chord with 60 inboard and n_outboard outboard channels."""
    r_inboard = np.linspace(0.30, 0.845, 60)
    r_outboard = np.linspace(0.852, 1.40, n_outboard)
    r_channel = np.concatenate([r_inboard, r_outboard])[None, :]
    rho = np.abs(r_channel - 0.85) / 0.55
    profile = 1.0 - 0.8 * rho**2
    y = np.where(r_channel < 0.85, np.maximum(profile + inboard_offset, 0.01), profile)
    err = np.full(y.shape, 0.02)
    return rho, r_channel, y, err


class TestCleanFitRows:
    def test_drops_far_sol_invalid_readings_coupled_and_applies_floor(self):
        x = np.array([[0.05, 0.3, 0.6, 0.9, 1.15]])
        te_y = np.array([[2.0, 1.5, 0.0, 0.5, 0.1]])
        te_err = np.array(
            [[0.01, 0.1, 0.01, 0.1, 0.01]]
        )  # ch 0 below 2% floor, ch 2 zero val
        ne_y = np.array([[1.0, 0.8, 0.6, 0.4, 0.1]])
        ne_err = np.array([[0.05, 1.2, 0.05, 0.05, 0.01]])  # ch 1 err > val
        fi = ShotFitInput(
            x=x,
            te_y=te_y,
            te_err=te_err,
            ne_y=ne_y,
            ne_err=ne_err,
            time=np.array([0.5]),
        )

        out = clean_fit_rows(fi, shot=1)

        # ch 1 (huge ne_err), ch 2 (zero te_y), ch 4 (rho > 1.1) dropped in both Te and ne
        assert np.flatnonzero(np.isfinite(out.te_y[0])).tolist() == [0, 3]
        assert np.flatnonzero(np.isfinite(out.ne_y[0])).tolist() == [0, 3]
        assert np.isnan(out.x[0, 4])
        # ch 0 error floored from 0.01 to 2% of 2.0 = 0.04
        np.testing.assert_allclose(out.te_err[0, 0], 0.04)

    def test_pre_masked_single_variable_channel_leaves_other_variable_intact(self):
        x = np.array([[0.05, 0.3, 0.6, 0.9]])
        te_y = np.array([[2.0, np.nan, 1.0, 0.4]])
        te_err = np.array([[0.1, np.nan, 0.1, 0.05]])
        ne_y = np.array([[1.0, 0.8, 0.6, 0.4]])
        ne_err = np.array([[0.05, 0.05, 0.05, 0.04]])
        fi = ShotFitInput(
            x=x,
            te_y=te_y,
            te_err=te_err,
            ne_y=ne_y,
            ne_err=ne_err,
            time=np.array([0.5]),
        )

        out = clean_fit_rows(fi, shot=1)

        assert np.isnan(out.te_y[0, 1])
        assert np.isfinite(out.ne_y[0, 1])


class TestDropPoorCoverageRows:
    def test_keeps_well_covered_and_drops_no_core_no_edge_and_wide_gap(self):
        x_good = np.linspace(0.05, 1.0, 12)
        x_no_core = np.linspace(0.15, 1.0, 12)
        x_no_edge = np.linspace(0.05, 0.75, 12)
        x_gap = np.array(
            [0.05, 0.12, 0.20, 0.30, 0.35, 0.80, 0.85, 0.90, 0.95, 1.0, 1.02, 1.05]
        )
        # Core channels plus one far-SOL point in (1.05, 1.1] must not bypass the edge gate
        x_sol_only = np.array(
            [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 1.08]
        )
        x = np.vstack([x_good, x_no_core, x_no_edge, x_gap, x_sol_only])
        y = np.ones_like(x)
        e = np.full_like(x, 0.05)
        fi = ShotFitInput(
            x=x,
            te_y=y,
            te_err=e,
            ne_y=y.copy(),
            ne_err=e.copy(),
            time=np.arange(5, dtype=float),
        )

        out = drop_poor_coverage_rows(fi, shot=1)

        assert np.isfinite(out.te_y[0]).all()
        assert np.isnan(out.te_y[1]).all()
        assert np.isnan(out.te_y[2]).all()
        assert np.isnan(out.te_y[3]).all()
        assert np.isnan(out.te_y[4]).all()


class TestFluxFunctionCheck:
    def test_agreeing_branches_survive(self):
        rho, r_ch, y, err = two_branch_slice(inboard_offset=0.05)
        inboard = low_side_channels(rho, r_ch)

        diff = branch_disagreement_core_frac(rho[0], y[0], err[0], inboard[0])
        te_out, te_err_out, ne_out, ne_err_out = drop_non_flux_function_slices(
            rho, y, err, y, err, inboard, shot=1
        )

        assert diff < 0.1
        assert np.isfinite(te_out).all()
        assert np.isfinite(te_err_out).all()
        assert np.isfinite(ne_out).all()
        assert np.isfinite(ne_err_out).all()

    def test_strongly_divergent_branches_drop_entire_slice_for_both_variables(self):
        rho, r_ch, te_bad, err = two_branch_slice(inboard_offset=0.45)
        _, _, ne_good, _ = two_branch_slice(inboard_offset=0.0)
        inboard = low_side_channels(rho, r_ch)

        te_out, te_err_out, ne_out, ne_err_out = drop_non_flux_function_slices(
            rho, te_bad, err, ne_good, err, inboard, shot=1
        )

        assert np.isnan(te_out).all()
        assert np.isnan(te_err_out).all()
        assert np.isnan(ne_out).all()
        assert np.isnan(ne_err_out).all()

    def test_single_spike_does_not_trip_flux_function_check(self):
        rho, r_ch, y, err = two_branch_slice(inboard_offset=0.0)
        y[0, 90] += 2.0
        inboard = low_side_channels(rho, r_ch)

        te_out, _, ne_out, _ = drop_non_flux_function_slices(
            rho, y, err, y, err, inboard, shot=1
        )

        assert np.isfinite(te_out).all()
        assert np.isfinite(ne_out).all()
