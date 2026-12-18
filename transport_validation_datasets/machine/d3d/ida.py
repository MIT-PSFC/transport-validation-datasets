"""The DIII-D IDA profile databases, and one IDA file's slices as unprocessed readings.

IDA (integrated data analysis) fits Te and ne with a GP on the poloidal flux grid of its reconstruction,
and the workflow carries those fits onto rho_tor_norm (the ida fit method).
No disruption-py or MDSplus here, so all of it is testable offline.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from loguru import logger

from transport_validation_datasets.windows import read_shotlist

# The directory a database's shotlist name is resolved in
D3D_DIR = Path(__file__).parent

# IDA file variable (with an _err companion) -> standardized reading name
IDA_READINGS = {"T_e": "ida_t_e", "n_e": "ida_n_e"}

# Float rounding of a window end minus its slice time stays far below this [s]
LOOKAHEAD_TOLERANCE = 1e-6


@dataclass(frozen=True)
class IdaDatabase:
    """An IDA profile database: a file pattern (may hold * wildcards) and, when set, the only shots it serves."""

    pattern: str
    shots: frozenset[int] | None = None

    def serves(self, shot: int) -> bool:
        """Whether the database serves a shot.

        Args:
            shot: Shot number.

        Returns:
            True when the database has no shotlist or the shot is on it.
        """
        return self.shots is None or shot in self.shots

    def path(self, shot: int) -> Path | None:
        """Find the file of a shot in this database.

        A folder may hold several files of one shot, each fit over a window of the shot.
        The file with the most time slices is taken, the first by name among equals.

        Args:
            shot: Shot number.

        Returns:
            The file, None when no file matches the pattern or the database does not serve the shot.
        """
        if not self.serves(shot):
            return None
        candidate_name = self.pattern.format(shot=shot)
        candidate = Path(candidate_name)
        matches = sorted(candidate.parent.glob(candidate.name))
        if len(matches) <= 1:
            return matches[0] if matches else None
        slice_counts = [_time_slice_count(match) for match in matches]
        # argmax keeps the first of equal counts, the first by name
        index_most = np.argmax(slice_counts)
        path_most = matches[index_most]
        logger.warning(
            f"Shot {shot}: {len(matches)} IDA files match {candidate}, "
            f"using {path_most} with {slice_counts[index_most]} time slices"
        )
        return path_most

    def available_shots(self) -> set[int]:
        """Every shot this database has a file for and serves.

        Returns:
            The shots.
        """
        pattern_path = Path(self.pattern)
        name_escaped = re.escape(pattern_path.name)
        name_regex = name_escaped.replace(re.escape("{shot}"), r"(\d+)").replace(
            re.escape("*"), ".*"
        )
        name_re = re.compile(name_regex)
        name_glob = pattern_path.name.format(shot="*")
        shots = set()
        for path in pattern_path.parent.glob(name_glob):
            match = name_re.fullmatch(path.name)
            if match:
                shots.add(int(match.group(1)))
        if self.shots is not None:
            shots &= self.shots
        return shots


def _time_slice_count(path: Path) -> int:
    """Count the time slices of an IDA file from its header.

    Args:
        path: The IDA file.

    Returns:
        The size of its time dimension, -1 when the file cannot be opened,
        so a readable file is always taken over it.
    """
    try:
        with xr.open_dataset(path) as ida_file:
            return ida_file.sizes.get("time", 0)
    except (OSError, ValueError) as error:
        # xarray raises ValueError when no backend can open the file
        logger.warning(f"IDA file {path} cannot be opened: {error!r}")
        return -1


def ida_databases(entries: list[dict[str, str]]) -> list[IdaDatabase]:
    """Build the IDA databases of the settings, in priority order.

    Args:
        entries: One {"pattern": ..., "shotlist": ...} table per database (D3DSettings.ida_databases).
            A shotlist is a file name in this package's d3d directory, absent for a database that serves every shot.

    Returns:
        The databases.
    """
    databases = []
    for entry in entries:
        shotlist_name = entry.get("shotlist")
        shots = None
        if shotlist_name is not None:
            shotlist, _ = read_shotlist(D3D_DIR / shotlist_name)
            shots = frozenset(shotlist)
        databases.append(IdaDatabase(pattern=entry["pattern"], shots=shots))
    return databases


def find_ida_path(shot: int, databases: list[IdaDatabase]) -> Path | None:
    """Find the shot's IDA file in the first database that has one.

    Args:
        shot: Shot number.
        databases: The databases in priority order.

    Returns:
        The file, None when no database has one for the shot.
    """
    for database in databases:
        path = database.path(shot)
        if path is not None:
            return path
    return None


def find_ida_shots(databases: list[IdaDatabase]) -> list[int]:
    """List every shot some database has a file for and serves.

    Args:
        databases: The databases.

    Returns:
        The shots, sorted.
    """
    shots: set[int] = set()
    for database in databases:
        shots |= database.available_shots()
    return sorted(shots)


def ida_dataset(
    path: Path, shot: int, max_lookahead: float, max_core_te: float
) -> xr.Dataset:
    """Read one IDA file's slices as unprocessed readings, ready for snap_to_grid.

    Each IDA slice is the MAP profile of the GP fit of Te and ne on the psi_N points of IDA,
    with its 1-sigma error (_ida_errors), in either file format.
    The psi_N points are static per file and only differ between databases,
    but they are repeated per slice so they place like the readings.
    Times are milliseconds in the file.
    Each fit uses the data of a window centered on its slice time, from time_win_start to time_win_end [s].
    A slice whose window ends more than max_lookahead after its time is dropped.
    A file or slice without a window end is kept, since IDA-lite fits a 20 ms window by default.
    A slice whose Te at the innermost psi_N point is above max_core_te is dropped.
    Only the variables used here are read from the file.
    A file that cannot be opened raises OSError or ValueError,
    one without a variable of either format KeyError.

    Args:
        path: The IDA file.
        shot: Shot number.
        max_lookahead: Longest time a fit window may reach past its slice time [s].
        max_core_te: Highest Te a slice may hold at the innermost psi_N point [eV].

    Returns:
        ida_psi_n, ida_t_e [eV], ida_n_e [m^-3] and their _error on ("idx", "ida_point"),
        with "time" [s] and "shot" coords.

    Raises:
        KeyError: If the file has no time or psi_n coordinate.
    """
    with xr.open_dataset(path) as ida_file:
        # A dimension without its coordinate would read as a 0, 1, 2, ... index
        for name_coordinate in ("time", "psi_n"):
            if name_coordinate not in ida_file.coords:
                raise KeyError(f"{path} has no {name_coordinate} coordinate")
        names_read = _ida_variable_names(ida_file)
        ida_read = ida_file[names_read]
        ida = ida_read.load().sortby("time")
    if "time_win_end" in ida:
        time_slice = ida["time"].values / 1e3
        time_window_end = ida["time_win_end"].values
        lookahead = time_window_end - time_slice
        lookahead_limit = max_lookahead + LOOKAHEAD_TOLERANCE
        with np.errstate(invalid="ignore"):
            mask_lookahead_over = lookahead > lookahead_limit
        n_over = np.count_nonzero(mask_lookahead_over)
        if n_over:
            max_lookahead_ms = max_lookahead * 1e3
            logger.info(
                f"Shot {shot}: dropped {n_over} of {time_slice.size} IDA slices "
                f"whose fit window ends over {max_lookahead_ms:g} ms after the slice"
            )
        ida = ida.isel(time=~mask_lookahead_over)
    psi_n_values = ida["psi_n"].values
    index_core = np.nanargmin(psi_n_values)
    te_core = ida["T_e"].isel(psi_n=index_core).values
    with np.errstate(invalid="ignore"):
        mask_core_te_over = te_core > max_core_te
    n_core_over = np.count_nonzero(mask_core_te_over)
    if n_core_over:
        max_core_te_keV = max_core_te / 1e3
        logger.info(
            f"Shot {shot}: dropped {n_core_over} of {te_core.size} IDA slices "
            f"whose core Te is over {max_core_te_keV:g} keV"
        )
    ida = ida.isel(time=~mask_core_te_over)
    ida_time = ida["time"].values / 1e3
    psi_n_points = np.asarray(ida["psi_n"].values, dtype=float)
    psi_n_rows = np.tile(psi_n_points, (ida_time.size, 1))
    data_vars = {"ida_psi_n": (("idx", "ida_point"), psi_n_rows)}
    for ida_name, reading_name in IDA_READINGS.items():
        readings = ida[ida_name].transpose("time", "psi_n").values
        errors = _ida_errors(ida, ida_name)
        data_vars[reading_name] = (("idx", "ida_point"), readings.astype(float))
        data_vars[f"{reading_name}_error"] = (("idx", "ida_point"), errors)
    return xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("idx", ida_time),
            "shot": ("idx", np.repeat(shot, ida_time.size)),
            "ida_point": np.arange(psi_n_points.size),
        },
    )


def has_sample_std_errors(path: Path) -> bool:
    """Check whether an IDA file has the older format, whose errors are the standard deviation of the posterior samples.

    Args:
        path: The IDA file.

    Returns:
        True when every variable of IDA_READINGS has its _err companion, False for the quantile format.
    """
    with xr.open_dataset(path) as ida_file:
        return all(f"{ida_name}_err" in ida_file for ida_name in IDA_READINGS)


def _ida_variable_names(ida_file: xr.Dataset) -> list[str]:
    """List the variables of an IDA file that ida_dataset reads, for the format of the file.

    Args:
        ida_file: The opened IDA file, not loaded.

    Returns:
        The values and errors of IDA_READINGS, and time_win_end when the file has it.
    """
    names = []
    for ida_name in IDA_READINGS:
        names.append(ida_name)
        if f"{ida_name}_err" in ida_file:
            names.append(f"{ida_name}_err")
        else:
            names.extend([f"{ida_name}_err_low", f"{ida_name}_err_up"])
    if "time_win_end" in ida_file:
        names.append("time_win_end")
    return names


def _ida_errors(ida: xr.Dataset, ida_name: str) -> np.ndarray:
    """Read the 1-sigma error of one IDA variable from either file format.

    Both formats hold the MAP profile under ida_name.
    The older format holds {ida_name}_err, the standard deviation of the posterior samples.
    The quantile format holds {ida_name}_err_low and {ida_name}_err_up,
    the distances from the posterior median to its 15.87 and 84.13 percent quantiles,
    and stores no samples, so the error is their mean, half the 68 percent interval.
    IDA-lite pairs the MAP with the same mean when it writes one symmetric error.

    Args:
        ida: The loaded IDA file.
        ida_name: Variable name in the file (a key of IDA_READINGS).

    Returns:
        (n_slices, n_points) errors in the units of the variable.
    """
    name_std = f"{ida_name}_err"
    if name_std in ida:
        errors_std = ida[name_std].transpose("time", "psi_n").values
        return errors_std.astype(float)
    name_low = f"{ida_name}_err_low"
    name_up = f"{ida_name}_err_up"
    errors_low = ida[name_low].transpose("time", "psi_n").values.astype(float)
    errors_up = ida[name_up].transpose("time", "psi_n").values.astype(float)
    errors_half_interval = 0.5 * (errors_low + errors_up)
    return errors_half_interval
