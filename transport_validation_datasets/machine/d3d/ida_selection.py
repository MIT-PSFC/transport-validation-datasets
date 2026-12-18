"""Choose one IDA folder per DIII-D shot among builds that each read one folder.

A shot may have IDA files in several folders, fit with different IDA-lite settings.
Each folder is built up to its internal store in a data_assembly_dir of its own,
with that folder as its only IDA database,
since builds in one data_assembly_dir share their stage files.
link_selected_builds keeps for each shot the build whose store holds the most fresh profiles,
and links its unprocessed and fit files into the data_assembly_dir of the final build,
where the stack stage runs as usual:

    uv run python -m transport_validation_datasets.machine.d3d.ida_selection <final_dir> <build_dir> [<build_dir> ...]
"""

from pathlib import Path

import fire
import pandas as pd
import xarray as xr
from loguru import logger

from transport_validation_datasets import EPISODE_DIM, TIME_DIM
from transport_validation_datasets.machine.d3d.d3d_dataset import D3DDataWorkflow
from transport_validation_datasets.machine.d3d.ida import has_sample_std_errors
from transport_validation_datasets.workflow import (
    FIT_RESULTS_DIR_NAME,
    STORES_DIR_NAME,
    UNPROCESSED_DIR_NAME,
)

# The table of every candidate of every shot, written into the final build
SELECTION_TABLE_NAME = "ida_build_selection.csv"


def link_selected_builds(final_dir: Path | str, *build_dirs: Path | str) -> None:
    """Link the files of the chosen build of every shot into the final build, and write the table of the choice.

    For each shot the build whose internal store holds the most fresh profiles is chosen.
    A store counts only the usable profiles of the kept segment, as the min_fresh_profiles floor does,
    and leaves out a shot that fails it.
    Among equal counts an IDA file of the older format is chosen (has_sample_std_errors), then the earlier build.
    The unprocessed and fit files of the chosen build are linked into the stage directories of final_dir,
    after every earlier link there is removed, so the final build holds exactly the chosen shots.
    The table lists every candidate of every shot (SELECTION_TABLE_NAME in final_dir).

    Args:
        final_dir: data_assembly_dir of the final build.
        *build_dirs: data_assembly_dir of each folder build in priority order, each holding one internal store.

    Raises:
        ValueError: If no build holds a shot, a build holds no internal store or several,
            a chosen file is missing from its build,
            or a stage directory of final_dir holds a shot file that is not a link.
    """
    final_dir = Path(final_dir)
    candidates = []
    for build_order, build_dir in enumerate(build_dirs):
        build_path = Path(build_dir)
        build_candidates = _store_candidates(build_path, build_order)
        candidates.extend(build_candidates)
    if not candidates:
        raise ValueError(f"No shot in the stores of the builds {build_dirs}")
    table = pd.DataFrame(candidates)
    # Most fresh profiles first, then the older format, then the earlier build
    table_ranked = table.sort_values(
        ["shot", "n_fresh_profiles", "sample_std_errors", "build_order"],
        ascending=[True, False, False, True],
    )
    table_best = table_ranked.groupby("shot").head(1)
    table["selected"] = table.index.isin(table_best.index)

    fit_method = D3DDataWorkflow.fit_methods[0]
    stage_dirs = (Path(UNPROCESSED_DIR_NAME), Path(FIT_RESULTS_DIR_NAME) / fit_method)
    links = []
    for row in table_best.itertuples():
        file_name = f"{row.shot}.nc"
        # A relative target would resolve against the directory of the link
        build_path = Path(row.build_dir).absolute()
        for stage_dir in stage_dirs:
            path_target = build_path / stage_dir / file_name
            if not path_target.exists():
                raise ValueError(
                    f"Shot {row.shot}: {path_target} is missing from its build"
                )
            path_link = final_dir / stage_dir / file_name
            links.append((path_link, path_target))

    # Checked whole before any link changes, so a refused run leaves the final build as it was
    paths_old = []
    for stage_dir in stage_dirs:
        stage_dir_final = final_dir / stage_dir
        stage_dir_final.mkdir(parents=True, exist_ok=True)
        paths_old.extend(stage_dir_final.glob("*.nc"))
    paths_not_link = [path for path in paths_old if not path.is_symlink()]
    if paths_not_link:
        raise ValueError(
            f"{len(paths_not_link)} shot files in {final_dir} are not links, "
            f"the final build holds only links to the chosen builds: {paths_not_link[:3]}"
        )
    for path in paths_old:
        path.unlink()
    for path_link, path_target in links:
        path_link.symlink_to(path_target)

    table_path = final_dir / SELECTION_TABLE_NAME
    table.to_csv(table_path, index=False)
    shots_per_build = table_best["build_dir"].value_counts()
    for build_dir, n_shots in shots_per_build.items():
        logger.info(f"{n_shots} shots from {build_dir}")
    logger.info(
        f"Linked {len(table_best)} shots into {final_dir}, "
        f"every candidate listed in {table_path}"
    )


def _store_candidates(build_dir: Path, build_order: int) -> list[dict]:
    """List every shot of the internal store of one build as a candidate.

    Args:
        build_dir: data_assembly_dir of the build.
        build_order: Place of the build in the priority order.

    Returns:
        One row per shot: shot, build_order, build_dir, n_fresh_profiles, sample_std_errors, and ida_file.

    Raises:
        ValueError: If the build holds no internal store or several.
    """
    stores_dir = build_dir / STORES_DIR_NAME
    store_matches = stores_dir.glob("*_internal.zarr")
    store_paths = sorted(store_matches)
    if len(store_paths) != 1:
        raise ValueError(
            f"{stores_dir} holds {len(store_paths)} internal stores, expected one"
        )
    with xr.open_zarr(store_paths[0], consolidated=True) as ds_store:
        shots = ds_store[EPISODE_DIM].values
        fresh_profiles = ds_store["fresh_profile"].sum(TIME_DIM)
        n_fresh_profiles = fresh_profiles.values
        ida_files = ds_store["ida_file"].values
    rows = []
    for shot, n_fresh, ida_file in zip(shots, n_fresh_profiles, ida_files):
        ida_path = Path(ida_file)
        rows.append(
            {
                "shot": int(shot),
                "build_order": build_order,
                "build_dir": str(build_dir),
                "n_fresh_profiles": int(n_fresh),
                "sample_std_errors": has_sample_std_errors(ida_path),
                "ida_file": str(ida_path),
            }
        )
    return rows


if __name__ == "__main__":
    fire.Fire(link_selected_builds)
