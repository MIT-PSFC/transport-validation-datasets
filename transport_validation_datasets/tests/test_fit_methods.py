"""Fast paired-channel test for zk and slow regression test across all registered fit methods."""

import numpy as np
import pytest

from transport_validation_datasets import PACKAGE_ROOT
from transport_validation_datasets.gp_fitting.batch_io import (
    STATUS_OK,
    STATUS_REPAIRED,
    FitBatch,
    FitBounds,
    ShotFitInput,
    unpack_fit_batch,
)
from transport_validation_datasets.gp_fitting.registry import (
    WORKER_MODULES,
    load_worker,
)
from transport_validation_datasets.gp_fitting.zk.gp import fit_profile
from transport_validation_datasets.machine.mast.mast_dataset import (
    MASTDataWorkflow,
    MASTSettings,
)
from transport_validation_datasets.workflow import (
    STORED_RHO_TOR_NORM_MAX,
    _fit_anchors,
)

FIXTURE = PACKAGE_ROOT / "tests" / "test_outputs" / "mast_28956_t0p179.npz"
SHOT = 28956
SLICE_TIME = 0.179

MAST_BOUNDS = MASTDataWorkflow.fit_bounds
MAST_SETTINGS = MASTSettings()
MAST_ANCHORS = _fit_anchors(MAST_SETTINGS)
X_STAR = MASTDataWorkflow.fit_rho_tor_norm
MIN_POINTS = MASTDataWorkflow.fit_min_points


def ensure_fixture():
    if FIXTURE.exists():
        return
    from transport_validation_datasets.machine.mast.mast_dataset import (
        LEVEL2_PATH,
        _store_path_exists,
    )

    if not _store_path_exists(f"{LEVEL2_PATH}/{SHOT}.zarr"):
        pytest.skip("no cached fixture and the MAST level 2 store is not reachable")
    staging_dir = FIXTURE.parent / "fixture_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    shotlist_file = staging_dir / "shotlist.txt"
    shotlist_file.write_text(f"{SHOT}\n")
    workflow = MASTDataWorkflow(
        ds_name="fit_methods_fixture",
        data_assembly_dir=staging_dir,
        shotlist_file=shotlist_file,
    )
    workflow.make_unprocessed_data_files()
    (batch_id,) = workflow.stage_fit_batches([SHOT])
    staged_batch = unpack_fit_batch(workflow._batch_in_path(batch_id))
    fit_input = staged_batch.shot_inputs[SHOT]
    i = int(np.argmin(np.abs(fit_input.time - SLICE_TIME)))
    np.savez_compressed(
        FIXTURE,
        x=np.asarray(fit_input.x[i], dtype=np.float32),
        te_y=np.asarray(fit_input.te_y[i], dtype=np.float32),
        te_err=np.asarray(fit_input.te_err[i], dtype=np.float32),
        ne_y=np.asarray(fit_input.ne_y[i], dtype=np.float32),
        ne_err=np.asarray(fit_input.ne_err[i], dtype=np.float32),
        time=np.float32(fit_input.time[i]),
    )


def fixture_batch() -> FitBatch:
    ensure_fixture()
    data = np.load(FIXTURE)
    one = lambda name: np.asarray(data[name], dtype=np.float64)[None]  # noqa: E731
    shot_input = ShotFitInput(
        x=one("x"),
        te_y=one("te_y"),
        te_err=one("te_err"),
        ne_y=one("ne_y"),
        ne_err=one("ne_err"),
        time=np.array([float(data["time"])]),
    )
    return FitBatch(
        shot_inputs={SHOT: shot_input},
        x_star=X_STAR,
        min_points=MIN_POINTS,
        scale_per_slice=True,
        bounds=MAST_BOUNDS,
        anchors=MAST_ANCHORS,
        pedestal_rho_tor_norm=MAST_SETTINGS.pedestal_rho_tor_norm,
        sol_extension=MAST_SETTINGS.sol_extension,
    )


class TestPairedChannels:
    def test_paired_channels_fit_cleanly_without_point_merging_artifacts(self):
        # Two branches 0.003 apart in rho, as MAST's inboard and outboard channels interleave.
        x_branch = np.linspace(0.03, 1.0, 40)
        x_ch = np.concatenate([x_branch, x_branch + 0.003])
        y_ch = np.maximum(1.0 - 0.9 * x_ch**2, 0.02)
        err_ch = np.full(x_ch.shape, 0.02)
        x_eval = np.array([0.05, 0.3, 0.7])

        pf = fit_profile(x_ch, y_ch, err_ch, x_eval, FitBounds(), MAST_ANCHORS["te"])

        assert pf is not None
        expected = 1.0 - 0.9 * x_eval**2
        assert np.allclose(pf.fit, expected, atol=0.04)


@pytest.mark.slow
@pytest.mark.parametrize("method", sorted(WORKER_MODULES))
def test_regression_slice_fits_usable(method):
    worker = load_worker(method)
    batch = fixture_batch()

    try:
        outputs = worker.fit_batch(batch, num_workers=1)
    except NotImplementedError:
        pytest.skip(f"fit method '{method}' is not implemented yet")

    so = outputs[SHOT]
    shot_input = batch.shot_inputs[SHOT]
    stored = X_STAR <= STORED_RHO_TOR_NORM_MAX + 1e-9
    for name in ("te", "ne"):
        status = int(getattr(so, f"{name}_status")[0])
        assert status in (STATUS_OK, STATUS_REPAIRED), f"{name} status {status}"
        fit = getattr(so, f"{name}_fit")[0]
        mask_fit_expected = np.ones(X_STAR.size, dtype=bool)
        if method == "ida":
            y_points = getattr(shot_input, f"{name}_y")[0]
            err_points = getattr(shot_input, f"{name}_err")[0]
            x_points = shot_input.x[0]
            mask_point = (
                np.isfinite(x_points) & np.isfinite(y_points) & np.isfinite(err_points)
            )
            mask_fit_expected = X_STAR <= x_points[mask_point].max()
        fit_expected = fit[mask_fit_expected]
        fit_stored_expected = fit[stored & mask_fit_expected]
        assert np.isfinite(fit_expected).all()
        assert (fit_stored_expected >= 0.0).all()
