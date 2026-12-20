"""The zk worker's per-slice robustness, without a real GP fit.

The per-variable fit is monkeypatched on a three-slice batch:
one slice raises, comes back non-finite, or has too few effective inliers,
and the batch must report that slice with the right STATUS_* while the others stay STATUS_OK.
"""

from functools import partial

import numpy as np
import pytest

import transport_validation_datasets.gp_fitting.worker_zk as worker_zk
from transport_validation_datasets.gp_fitting.batch_io import (
    STATUS_CULLED,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_SKIPPED,
    FitAnchors,
    FitBatch,
    ShotFitInput,
    default_fit_bounds,
)
from transport_validation_datasets.gp_fitting.worker_base import (
    VariableFit,
    map_slices,
)
from transport_validation_datasets.gp_fitting.zk.gp import HYP_NAMES, ProfileFit

X_CHANNELS = np.linspace(0.05, 0.95, 8)
X_STAR = np.linspace(0.0, 1.6, 17)
# A value no profile reaches, marking the slice that must fail
BAD_MARKER = 999.0
BAD_SLICE = 1
N_SLICES = 3


def _anchors() -> FitAnchors:
    return FitAnchors(
        value=np.array([[1.3, 0.0, 0.01]]), grad=np.array([[1.3, 0.0, 0.1]])
    )


def _batch() -> FitBatch:
    x_rows = np.tile(X_CHANNELS, (N_SLICES, 1))
    y_rows = np.tile(1.0 - 0.8 * X_CHANNELS**2, (N_SLICES, 1))
    y_rows[BAD_SLICE, 0] = BAD_MARKER
    err_rows = np.full(x_rows.shape, 0.05)
    shot_input = ShotFitInput(
        x=x_rows,
        te_y=y_rows,
        te_err=err_rows,
        ne_y=y_rows.copy(),
        ne_err=err_rows,
        time=np.arange(N_SLICES, dtype=float),
    )
    return FitBatch(
        shot_inputs={1: shot_input},
        x_star=X_STAR,
        min_points=6,
        scale_per_slice=True,
        bounds=default_fit_bounds(),
        anchors={"te": _anchors(), "ne": _anchors()},
        pedestal_rho_tor_norm=1.0,
        sol_extension="secant",
    )


def _is_bad(y: np.ndarray) -> bool:
    return bool(np.nanmax(y) >= BAD_MARKER)


def _healthy_fit(n_eff: float = 7.5) -> ProfileFit:
    profile = np.maximum(1.0 - X_STAR**2, 0.0)
    return ProfileFit(
        fit=profile,
        std=np.full_like(profile, 0.05),
        latent_std=np.full_like(profile, 0.04),
        grad=-2.0 * X_STAR,
        grad_std=np.full_like(profile, 0.1),
        hyps=np.ones(len(HYP_NAMES)),
        weights=np.ones(X_CHANNELS.size),
        n_eff=n_eff,
        w_rms=0.9,
    )


def _expected_statuses(bad_status: int = STATUS_FAILED) -> list[int]:
    expected = np.full(N_SLICES, STATUS_OK)
    expected[BAD_SLICE] = bad_status
    return expected.tolist()


def test_slice_that_raises_fails_alone_in_a_pool_and_raises_serially(monkeypatch):
    def fit_variable(x, y, err, *args):
        if _is_bad(y):
            raise RuntimeError("solver blew up")
        healthy = _healthy_fit()
        return VariableFit(
            fit=healthy.fit,
            std=healthy.std,
            latent_std=healthy.latent_std,
            grad=healthy.grad,
            grad_std=healthy.grad_std,
            hyps=healthy.hyps,
            status=STATUS_OK,
        )

    monkeypatch.setattr(worker_zk, "_fit_variable", fit_variable)

    guarded_fit_slice = partial(worker_zk._fit_slice, guarded=True)
    output = map_slices(guarded_fit_slice, _batch())[1]

    assert output.te_status.tolist() == _expected_statuses(STATUS_FAILED)
    assert output.ne_status.tolist() == _expected_statuses(STATUS_FAILED)
    assert np.isnan(output.te_fit[BAD_SLICE]).all()
    assert np.isfinite(output.te_fit[[0, 2]]).all()
    with pytest.raises(RuntimeError, match="solver blew up"):
        worker_zk.fit_batch(_batch(), num_workers=1)


def test_non_finite_fit_fails_alone(monkeypatch):
    def fit_profile(data_x, data_y, *args, **kwargs):
        healthy = _healthy_fit()
        if _is_bad(data_y):
            healthy.fit[:] = np.nan
        return healthy

    monkeypatch.setattr(worker_zk, "fit_profile", fit_profile)

    output = worker_zk.fit_batch(_batch(), num_workers=1)[1]

    assert output.te_status.tolist() == _expected_statuses(STATUS_FAILED)
    assert output.ne_status.tolist() == _expected_statuses(STATUS_FAILED)
    assert np.isnan(output.ne_fit[BAD_SLICE]).all()
    assert np.isfinite(output.ne_fit[[0, 2]]).all()


def test_low_effective_inliers_culls_slice(monkeypatch):
    def fit_profile(data_x, data_y, *args, **kwargs):
        return _healthy_fit(n_eff=2.0 if _is_bad(data_y) else 7.5)

    monkeypatch.setattr(worker_zk, "fit_profile", fit_profile)

    output = worker_zk.fit_batch(_batch(), num_workers=1)[1]

    assert output.te_status.tolist() == _expected_statuses(STATUS_CULLED)
    assert output.ne_status.tolist() == _expected_statuses(STATUS_CULLED)
    assert np.isnan(output.te_fit[BAD_SLICE]).all()
    assert np.isfinite(output.te_fit[[0, 2]]).all()


def test_too_few_points_skipped_and_small_min_points_not_falsely_culled(monkeypatch):
    batch = _batch()
    batch.min_points = 5
    si = batch.shot_inputs[1]
    # Slice 0 has only 4 valid points -> STATUS_SKIPPED
    # slice 1 has 5 valid points and n_eff=4.5 -> STATUS_OK
    si.te_y[0, 4:] = np.nan
    si.te_y[1, 5:] = np.nan

    def fit_profile(data_x, data_y, *args, **kwargs):
        return _healthy_fit(n_eff=4.5 if data_x.size == 5 else 7.5)

    monkeypatch.setattr(worker_zk, "fit_profile", fit_profile)

    output = worker_zk.fit_batch(batch, num_workers=1)[1]

    assert output.te_status.tolist() == [STATUS_SKIPPED, STATUS_OK, STATUS_OK]
    assert np.isnan(output.te_fit[0]).all()
    assert np.isfinite(output.te_fit[1]).all()
