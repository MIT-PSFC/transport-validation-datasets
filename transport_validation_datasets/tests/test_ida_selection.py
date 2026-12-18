"""Tests for the choice of one IDA folder build per DIII-D shot."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from transport_validation_datasets import EPISODE_DIM, TIME_DIM
from transport_validation_datasets.machine.d3d.ida_selection import (
    SELECTION_TABLE_NAME,
    link_selected_builds,
)
from transport_validation_datasets.workflow import (
    FIT_RESULTS_DIR_NAME,
    STORES_DIR_NAME,
    UNPROCESSED_DIR_NAME,
)

N_TIME = 20
STAGE_DIRS = (Path(UNPROCESSED_DIR_NAME), Path(FIT_RESULTS_DIR_NAME) / "ida")


def _ida_file(path: Path, sample_std_errors: bool) -> Path:
    """Write an IDA file of either format, with only the error variables"""
    if sample_std_errors:
        names = ["T_e_err", "n_e_err"]
    else:
        names = ["T_e_err_low", "T_e_err_up", "n_e_err_low", "n_e_err_up"]
    errors = np.ones(2)
    ds_ida = xr.Dataset({name: ("time", errors) for name in names})
    ds_ida.to_netcdf(path)
    return path


def _build(
    build_dir: Path, fresh_counts: dict[int, int], ida_files: dict[int, Path]
) -> Path:
    """Write the internal store and the shot files of one folder build"""
    shots = sorted(fresh_counts)
    fresh_profile = np.full((len(shots), N_TIME), np.nan, dtype=np.float32)
    for index_shot, shot in enumerate(shots):
        fresh_profile[index_shot, : N_TIME - 2] = 0.0
        fresh_profile[index_shot, : fresh_counts[shot]] = 1.0
    ida_paths = [str(ida_files[shot]) for shot in shots]
    ida_file = np.array(ida_paths, dtype=object)
    ds_store = xr.Dataset(
        {
            "fresh_profile": ((EPISODE_DIM, TIME_DIM), fresh_profile),
            "ida_file": ((EPISODE_DIM,), ida_file),
        },
        coords={EPISODE_DIM: shots},
    )
    stores_dir = build_dir / STORES_DIR_NAME
    stores_dir.mkdir(parents=True)
    ds_store.to_zarr(stores_dir / f"{build_dir.name}_internal.zarr", consolidated=True)
    for stage_dir in STAGE_DIRS:
        stage_dir_build = build_dir / stage_dir
        stage_dir_build.mkdir(parents=True)
        for shot in shots:
            (stage_dir_build / f"{shot}.nc").touch()
    return build_dir


def test_most_fresh_profiles_then_old_format_then_build_order(tmp_path):
    """Shot 1 goes to the build with more fresh profiles, shot 2 to the old format among equals,
    shot 3 to the earlier build among equals of one format, and shot 4 to its only build.
    A link of an earlier choice is removed."""
    quantile_a = _ida_file(tmp_path / "IDA_a_.cdf", sample_std_errors=False)
    quantile_b = _ida_file(tmp_path / "IDA_b_.cdf", sample_std_errors=False)
    sample_std_b = _ida_file(tmp_path / "IDA_b_std_.cdf", sample_std_errors=True)
    build_a = _build(
        tmp_path / "folder_a",
        {1: 12, 2: 12, 3: 12},
        {1: quantile_a, 2: quantile_a, 3: quantile_a},
    )
    build_b = _build(
        tmp_path / "folder_b",
        {1: 15, 2: 12, 3: 12, 4: 11},
        {1: quantile_b, 2: sample_std_b, 3: quantile_b, 4: quantile_b},
    )
    final_dir = tmp_path / "final"
    stale_dir = final_dir / UNPROCESSED_DIR_NAME
    stale_dir.mkdir(parents=True)
    (stale_dir / "9.nc").symlink_to(build_a / UNPROCESSED_DIR_NAME / "1.nc")

    link_selected_builds(final_dir, build_a, build_b)

    build_expected = {1: build_b, 2: build_b, 3: build_a, 4: build_b}
    for stage_dir in STAGE_DIRS:
        links = sorted((final_dir / stage_dir).glob("*.nc"))
        assert [path.name for path in links] == ["1.nc", "2.nc", "3.nc", "4.nc"]
        for shot, build_dir in build_expected.items():
            target = (final_dir / stage_dir / f"{shot}.nc").readlink()
            assert target == build_dir.absolute() / stage_dir / f"{shot}.nc"
    table = pd.read_csv(final_dir / SELECTION_TABLE_NAME)
    assert len(table) == 7
    table_selected = table[table["selected"]]
    shots_selected = table_selected["shot"].tolist()
    builds_selected = table_selected["build_dir"].tolist()
    pairs_selected = zip(shots_selected, builds_selected)
    selected = dict(pairs_selected)
    assert selected == {shot: str(path) for shot, path in build_expected.items()}
