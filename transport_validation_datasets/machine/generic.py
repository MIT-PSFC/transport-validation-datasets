import re
from dataclasses import dataclass, replace

import numpy as np
import xarray as xr
from eqdsk.cocos import COCOS, identify_cocos
from loguru import logger
from matplotlib.path import Path as PolygonPath
from scipy.constants import mu_0
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicHermiteSpline, RegularGridInterpolator
from scipy.special import xlogy

from transport_validation_datasets import TIME_COORD

IMAS_DOCS_URL = "https://imas-data-dictionary.readthedocs.io/en/latest/generated/ids"

# Attributes of the GEQDSK block make_geqdsk_dataset builds, freeqdsk names.
# Units are those of COCOS 1 to 8, the range cocos_from_signs returns, where the poloidal flux is per radian.
# The shot's COCOS number rides on the dataset's "cocos" attribute,
# and in the store as the per-shot cocos variable.
# "ref" is the IMAS data dictionary path, as for every other signal.
GEQDSK_SIGNAL_ATTRS = {
    "rmagx": {
        "description": "Major radius of the magnetic axis",
        "units": "m",
        "ref": "/equilibrium/time_slice(itime)/global_quantities/magnetic_axis/r",
    },
    "zmagx": {
        "description": "Height of the magnetic axis",
        "units": "m",
        "ref": "/equilibrium/time_slice(itime)/global_quantities/magnetic_axis/z",
    },
    "simagx": {
        "description": "Poloidal flux at the magnetic axis",
        "units": "Wb/rad",
        "ref": "/equilibrium/time_slice(itime)/global_quantities/psi_axis",
    },
    "sibdry": {
        "description": "Poloidal flux at the plasma boundary (LCFS)",
        "units": "Wb/rad",
        "ref": "/equilibrium/time_slice(itime)/global_quantities/psi_boundary",
    },
    "bcentr": {
        "description": "Vacuum toroidal field at rcentr, from the equilibrium reconstruction",
        "units": "T",
        "ref": "/equilibrium/vacuum_toroidal_field/b0",
    },
    "current": {
        "description": "Plasma current from the equilibrium reconstruction",
        "units": "A",
        "ref": "/equilibrium/time_slice(itime)/global_quantities/ip",
    },
    "rcentr": {
        "description": "Major radius bcentr is given at",
        "units": "m",
        "ref": "/equilibrium/vacuum_toroidal_field/r0",
    },
    "rleft": {
        "description": "Major radius of the inner edge of the psirz grid, r_grid[0]",
        "units": "m",
    },
    "rdim": {
        "description": "Radial extent of the psirz grid, r_grid[-1] - r_grid[0]",
        "units": "m",
    },
    "zmid": {
        "description": "Height of the center of the psirz grid",
        "units": "m",
    },
    "zdim": {
        "description": "Vertical extent of the psirz grid, z_grid[-1] - z_grid[0]",
        "units": "m",
    },
    "fpol": {
        "description": "Poloidal current function F = R B_phi on the psi_idx grid",
        "units": "T m",
        "ref": "/equilibrium/time_slice(itime)/profiles_1d/f",
    },
    "pres": {
        "description": "Plasma pressure on the psi_idx grid",
        "units": "Pa",
        "ref": "/equilibrium/time_slice(itime)/profiles_1d/pressure",
    },
    "ffprime": {
        "description": "F dF/dpsi on the psi_idx grid",
        "units": "T^2 m^2 rad/Wb",
        "ref": "/equilibrium/time_slice(itime)/profiles_1d/f_df_dpsi",
    },
    "pprime": {
        "description": "dp/dpsi on the psi_idx grid",
        "units": "Pa rad/Wb",
        "ref": "/equilibrium/time_slice(itime)/profiles_1d/dpressure_dpsi",
    },
    "qpsi": {
        "description": "Safety factor on the psi_idx grid",
        "units": "1",
        "ref": "/equilibrium/time_slice(itime)/profiles_1d/q",
    },
    "psirz": {
        "description": "Poloidal flux on the (r_grid, z_grid) grid",
        "units": "Wb/rad",
        "ref": "/equilibrium/time_slice(itime)/profiles_2d(i1)/psi",
    },
    "rbdry": {
        "description": "Major radius of the plasma boundary contour points, NaN padded",
        "units": "m",
        "ref": "/equilibrium/time_slice(itime)/boundary/outline/r",
    },
    "zbdry": {
        "description": "Height of the plasma boundary contour points, NaN padded",
        "units": "m",
        "ref": "/equilibrium/time_slice(itime)/boundary/outline/z",
    },
    "rlim": {
        "description": "Major radius of the limiter contour points",
        "units": "m",
        "ref": "/wall/description_2d(i1)/limiter/unit(i2)/outline/r",
    },
    "zlim": {
        "description": "Height of the limiter contour points",
        "units": "m",
        "ref": "/wall/description_2d(i1)/limiter/unit(i2)/outline/z",
    },
    # Coordinates
    "r_grid": {"description": "Major radius of the psirz grid points", "units": "m"},
    "z_grid": {"description": "Height of the psirz grid points", "units": "m"},
    "psi_idx": {
        "description": "Index on the uniform normalized poloidal flux grid of the "
        "1D profiles, 0 at the magnetic axis to 1 at the boundary"
    },
    "boundary_idx": {"description": "Index along the plasma boundary contour"},
    "limiter_idx": {"description": "Index along the limiter contour"},
}

# GEQDSK block, everything needed to rebuild the equilibrium of a slice.
# Every GEQDSK_SIGNAL_ATTRS entry but the coordinates.
# The five that are constant in time (rcentr, rleft, rdim, zmid, zdim) and the limiter contour
# are carried per slice in the stores like the rest: they compress to nothing and keep the layout uniform.
DATASET_EQUILIBRIUM_SIGNALS = tuple(
    name
    for name in GEQDSK_SIGNAL_ATTRS
    if name not in ("r_grid", "z_grid", "psi_idx", "boundary_idx", "limiter_idx")
)

# Store name -> GEQDSK block variable, the 0D signals copied from the block on every device.
# They share the COCOS of the block, so ip and b0 carry its signs.
EQUILIBRIUM_BLOCK_0D_SOURCES = {"ip": "current", "b0": "bcentr"}

# The 0D signals taken from the equilibrium reconstruction, on every device.
# add_equilibrium_signals copies the EQUILIBRIUM_BLOCK_0D_SOURCES from the block,
# and a device places the rest on the grid times of their reconstructions.
# The unprocessed stage holds them all from the last usable reconstruction (hold_from_usable_reconstructions).
# power_ohm is derived from the usable reconstructions and held the same way before it is smoothed (ohmic_power_on_grid).
EQUILIBRIUM_0D_SIGNALS = (
    *EQUILIBRIUM_BLOCK_0D_SOURCES,
    "energy_mhd",
    "beta_tor_norm",
    "volume",
    "minor_radius",
    "geometric_axis_r",
    "elongation",
    "triangularity_upper",
    "triangularity_lower",
)


def imas_url(ref: str) -> str:
    """Documentation URL of an IMAS data dictionary path.

    The form disruption-py records next to its paths: the IDS page, and an
    anchor of the path with the array indices ((itime), (i1)) dropped.

    Args:
        ref: Data dictionary path, e.g. /equilibrium/time_slice(itime)/profiles_1d/q.

    Returns:
        The URL.
    """
    parts = [re.sub(r"\(.*?\)", "", part) for part in ref.strip("/").split("/")]
    return f"{IMAS_DOCS_URL}/{parts[0]}.html#{'-'.join(parts)}"


def standardize_signal_attrs(ds: xr.Dataset) -> xr.Dataset:
    """Bring every variable's attributes onto one convention, for the stores.

    A data dictionary path under "imas" (disruption-py's key) moves to "ref" (this package's),
    and every ref without a url gets one (imas_url).
    A device's own description, units, or url always win.

    Args:
        ds: Dataset whose variables and coordinates are updated in place.

    Returns:
        The same dataset.
    """
    for name in list(ds.variables):
        attrs = dict(ds[name].attrs)
        if "imas" in attrs:
            path = attrs.pop("imas")
            attrs.setdefault("ref", path)
        if "ref" in attrs and "url" not in attrs:
            attrs["url"] = imas_url(attrs["ref"])
        ds[name].attrs = attrs
    return ds


# Width of the centered boxcar power_ohm and power_radiated are smoothed with, applied twice [s], see smoothed_power.
# It takes the sample-to-sample noise off the 1 kHz grid and keeps events a few milliseconds long.
# DIII-D's prad_tot arrives smoothed upstream with a 50 ms boxcar applied twice and is kept as it is.
POWER_SMOOTHING_WINDOW = 5e-3
# Width of the centered boxcar dW_pol/dt is averaged over before it enters power_ohm [s], the same on every device.
# Differenced between reconstructions 1 ms apart, the reconstruction jitter of W_pol is the largest noise of P_oh (DIII-D).
# A centered boxcar spans an odd sample count (centered_boxcar_mean), so 10 ms averages over 11 samples, 11 ms.
POLOIDAL_ENERGY_RATE_WINDOW = 10e-3

# Step of the uniform timebase every device is placed on [s], see make_uniform_1kHz_timebase.
UNIFORM_TIMEBASE_DT = 1e-3
# Decimals that pin a grid time to its step
TIMEBASE_DECIMALS = int(round(-np.log10(UNIFORM_TIMEBASE_DT)))

# A grid time carries a sample of its own when it sits this close to one [s].
# Only absorbs float round-off, everything shares the staged 1 kHz timebase.
SAMPLE_TIME_TOL = 1e-6

# How long an equilibrium or a 0D signal slower than the grid
# is held forward onto the 1 kHz timebase, in periods of its own sampling period.
# Above 1 to tolerate jitter in the sampling,
# low enough that nothing is carried across a real gap: the end of the shot, or a diagnostic dropping out.
MAX_HOLD_PERIODS = 1.5

# Shortest the GEQDSK block of a reconstruction is held in the stores, whatever its clock [s].
# Bridges the dropouts of single reconstructions
# (a 1 kHz EFIT failing a few slices, one missing 5 ms MAST reconstruction)
# that would otherwise cut the block.
# fresh_equilibrium still marks only the grid times a usable reconstruction lands on.
# The 0D signals taken from the reconstruction hold with no limit (hold_from_usable_reconstructions).
EQUILIBRIUM_HOLD_FLOOR = 10e-3

# How far a TS slice may sit from the reconstruction it maps through,
# in periods of the reconstruction's own sampling.
# Above 1 to tolerate clock jitter, low enough that nothing is borrowed across a real gap.
EQ_MATCH_MAX_PERIODS = 1.5

# A channel below psi_N 1 this far outside its reconstruction's boundary contour is in a private flux region [m],
# see map_ts_channels_to_rho_tor_norm.
PRIVATE_FLUX_MARGIN = 5e-3

# How Phi_N continues past the LCFS, see phi_n_map.
SOL_EXTENSIONS = ("secant", "tangent")

# The secant SOL extension takes its slope over psi_N from here to the LCFS.
SECANT_PSI_N = 0.95

# Outermost finite-q surfaces the logarithmic q tail of a diverted plasma is fit to, see phi_n_map.
Q_TAIL_FIT_SURFACES = 4

# Points of the dense psi_N table PhiNMap.psi_n inverts Phi_N on
NUM_INVERSE_POINTS = 4097

# A reconstruction whose boundary and axis psi sit closer than this has no usable flux map.
MIN_PSI_RANGE = 1e-10


def make_uniform_1kHz_timebase(max_time: float) -> np.ndarray:
    """Create a uniform timebase at 1 kHz up to the specified maximum time.

    This is the timebase used for all datasets.
    Built from an integer millisecond count to avoid problems with float accumulation.

    Args:
        max_time: The maximum time for the timebase [s].

    Returns:
        Times from 0 to max_time in 1 ms steps [s].
    """
    # Rounded well below one step first, so float noise never adds a step
    steps_to_max = np.round(max_time / UNIFORM_TIMEBASE_DT, TIMEBASE_DECIMALS + 3)
    last_step = int(np.ceil(steps_to_max))
    step_counts = np.arange(last_step + 1, dtype=np.float64)
    times = np.round(step_counts * UNIFORM_TIMEBASE_DT, TIMEBASE_DECIMALS)
    return times.astype("float32")


def make_geqdsk_dataset(
    shot_id,
    times,
    r_grid,
    z_grid,
    rmagx,
    zmagx,
    simagx,
    sibdry,
    bcentr,
    current,
    fpol,
    pres,
    ffprime,
    pprime,
    qpsi,
    psirz,
    rbdry,
    zbdry,
    cocos_input,
    rcentr,
    rlim=None,
    zlim=None,
):
    """Build an Xarray dataset holding every signal needed to recreate a GEQDSK file.

    FreeQDSK canonical names, psi per radian (COCOS 1 to 8), the convention cocos_input records.

    Args:
        shot_id: Shot number, repeated along 'idx' as the 'shot' coordinate.
        times: (n_t,) times of the reconstruction slices [s].
        r_grid: (n_r,) major radii of the psi grid columns [m], which also set rleft and rdim.
        z_grid: (n_z,) heights of the psi grid rows [m], which also set zmid and zdim.
        rmagx: (n_t,) major radius of the magnetic axis [m].
        zmagx: (n_t,) height of the magnetic axis [m].
        simagx: (n_t,) poloidal flux at the magnetic axis [Wb/rad].
        sibdry: (n_t,) poloidal flux at the plasma boundary [Wb/rad].
        bcentr: (n_t,) vacuum toroidal field at rcentr [T].
        current: (n_t,) plasma current [A].
        fpol: (n_t, n_psi) poloidal current function R*B_t [m*T].
        pres: (n_t, n_psi) plasma pressure [Pa].
        ffprime: (n_t, n_psi) F dF/dpsi [m^2*T^2/(Wb/rad)].
        pprime: (n_t, n_psi) dp/dpsi [Pa/(Wb/rad)].
        qpsi: (n_t, n_psi) safety factor.
        psirz: (n_t, n_r, n_z) poloidal flux on the (r_grid, z_grid)
            grid [Wb/rad].
        rbdry: (n_t, n_bdry) major radii of the boundary contour [m].
        zbdry: (n_t, n_bdry) heights of the boundary contour [m].
        cocos_input: COCOS convention the inputs follow, stored as the
            dataset's 'cocos' attribute.
        rcentr: Reference radius bcentr is quoted at [m].
            A machine or reconstruction constant that the grid does not determine.
        rlim: (n_lim,) major radii of the limiter contour [m].
            Static, and stored only when zlim is given too.
        zlim: (n_lim,) heights of the limiter contour [m].
            Static, and stored only when rlim is given too.

    Returns:
        Dataset with all GEQDSK signals on dim 'idx', with 'time'/'shot' coords.
    """
    rleft = r_grid[0]
    rdim = r_grid[-1] - r_grid[0]
    zmid = 0.5 * (z_grid[0] + z_grid[-1])
    zdim = z_grid[-1] - z_grid[0]

    ds_geqdsk = xr.Dataset(
        data_vars={
            # 0D time-invariant signals
            "rcentr": ([], rcentr),
            "rleft": ([], rleft),
            "zmid": ([], zmid),
            "rdim": ([], rdim),
            "zdim": ([], zdim),
            # 0D signals
            "rmagx": ("idx", rmagx),
            "zmagx": ("idx", zmagx),
            "simagx": ("idx", simagx),
            "sibdry": ("idx", sibdry),
            "bcentr": ("idx", bcentr),
            "current": ("idx", current),
            # 1D signals
            "qpsi": (("idx", "psi_idx"), qpsi),
            "fpol": (("idx", "psi_idx"), fpol),
            "pres": (("idx", "psi_idx"), pres),
            "ffprime": (("idx", "psi_idx"), ffprime),
            "pprime": (("idx", "psi_idx"), pprime),
            # 2D signals
            "psirz": (("idx", "r_grid", "z_grid"), psirz),
            # Boundary
            "rbdry": (("idx", "boundary_idx"), rbdry),
            "zbdry": (("idx", "boundary_idx"), zbdry),
            # Limiter (static - not time-dependent)
            **(
                {
                    "rlim": ("limiter_idx", rlim),
                    "zlim": ("limiter_idx", zlim),
                }
                if rlim is not None and zlim is not None
                else {}
            ),
        },
        coords={
            "time": ("idx", times),
            "shot": ("idx", np.repeat(shot_id, len(times), axis=0)),
            "r_grid": r_grid,
            "z_grid": z_grid,
            "psi_idx": np.arange(qpsi.shape[1]),
            "boundary_idx": np.arange(rbdry.shape[1]),
            **(
                {
                    "limiter_idx": np.arange(len(rlim)),
                }
                if rlim is not None
                else {}
            ),
        },
        attrs={
            "cocos": cocos_input,
        },
    )
    for name in ds_geqdsk.variables:
        if name in GEQDSK_SIGNAL_ATTRS:
            ds_geqdsk[name].attrs.update(GEQDSK_SIGNAL_ATTRS[name])

    return ds_geqdsk


def merge_standardized(
    datasets: list[xr.Dataset], equilibrium_attrs: dict, r0: float
) -> xr.Dataset:
    """Merge one shot's datasets on dim "idx" into its standardized dataset on (shot, time).

    Args:
        datasets: The shot's datasets, each on dim "idx" with "shot" and "time" coords.
        equilibrium_attrs: The GEQDSK block's attributes, its COCOS among them.
        r0: The radius b0 is given at [m].

    Returns:
        The merged dataset, with the block's attributes and r0,
        per shot like cocos, which the stack stage stores as the r0 variable.
    """
    ds_merged = xr.merge(datasets, compat="no_conflicts", join="outer")
    ds = ds_merged.set_index(idx=["shot", "time"]).unstack("idx")
    ds.attrs = dict(equilibrium_attrs)
    ds.attrs["r0"] = r0
    return ds


def snap_to_grid(ds: xr.Dataset, grid_times: np.ndarray) -> xr.Dataset:
    """Snap a reconstruction or a diagnostic (dim 'idx', 'time'/'shot' coords) onto grid_times.

    Each slice goes to its nearest grid time, no interpolation, no fill.
    The snap only absorbs sub-step jitter in the source clock:
    a slice up to half a step late lands on the earlier grid point, and a tie goes to the later one.
    Two slices landing on one grid point keep the later.
    Slices further than half a grid step outside the grid are dropped
    rather than piled onto the first or last grid time,
    since a slice from before or after the shot window is not a measurement of either end of it.
    Grid times left with no slice come back as NaN.

    Args:
        ds: Slices with dim 'idx' and 'time'/'shot' coords.
        grid_times: Uniform timebase to snap onto [s].

    Returns:
        The slices on grid_times, NaN at grid times with no slice.
    """
    grid_times = np.asarray(grid_times)
    step = float(np.median(np.diff(grid_times)))
    # Well below any real timing gap, far above float32 round-off at the grid step
    tol = 1e-4 * step

    shot_id = ds["shot"].values[0]
    in_range = (ds["time"].values >= grid_times[0] - 0.5 * step - tol) & (
        ds["time"].values <= grid_times[-1] + 0.5 * step + tol
    )
    ds = ds.isel(idx=in_range)
    efit_times = ds["time"].values

    # Nearest grid point per slice
    pos = np.searchsorted(grid_times, efit_times, side="left")
    left = np.clip(pos - 1, 0, len(grid_times) - 1)
    right = np.clip(pos, 0, len(grid_times) - 1)
    take_left = (grid_times[right] - efit_times) - (efit_times - grid_times[left]) > tol
    snapped = grid_times[np.where(take_left, left, right)]

    # snapped is non-decreasing (both arrays sorted), so duplicate slots are adjacent.
    # Keep the last slice that lands in each, then NaN-fill the empty grid times.
    keep = np.append(np.diff(snapped) != 0, True)[: snapped.size]
    ds = ds.drop_vars(["time", "shot"]).assign_coords(idx=snapped).isel(idx=keep)
    ds = ds.reindex(idx=grid_times).reset_index("idx", drop=True)
    return ds.assign_coords(
        time=("idx", grid_times),
        shot=("idx", np.repeat(shot_id, len(grid_times))),
    )


def snap_signals_to_grid(
    shot: int,
    source_times: np.ndarray,
    signals: dict[str, np.ndarray],
    grid_times: np.ndarray,
) -> dict[str, np.ndarray]:
    """Snap 0D signals sharing one clock onto the grid (snap_to_grid), for those taken from a reconstruction.

    Each lands on the grid time its reconstruction does, NaN between,
    so DataWorkflow.add_equilibrium_signals can hold it from the last usable reconstruction.

    Args:
        shot: Shot number.
        source_times: (n_source,) times of the samples [s].
        signals: (n_source,) values per signal name.
        grid_times: Uniform timebase to snap onto [s].

    Returns:
        (n_grid,) values per signal name.
    """
    ds_source = xr.Dataset(
        data_vars={name: ("idx", values) for name, values in signals.items()},
        coords={
            "time": ("idx", source_times),
            "shot": ("idx", np.repeat(shot, source_times.size)),
        },
    )
    ds_on_grid = snap_to_grid(ds_source, grid_times)
    return {name: ds_on_grid[name].values for name in signals}


def ts_channel_dataset(
    shot: int,
    ts_time: np.ndarray,
    r_rows: np.ndarray,
    z_rows: np.ndarray,
    te: np.ndarray,
    te_error: np.ndarray,
    ne: np.ndarray,
    ne_error: np.ndarray,
    timebase: np.ndarray,
) -> xr.Dataset:
    """Collect Thomson channel readings on their native timebase, ready for snap_to_grid.

    A reading is kept only where the value and its error are both finite and positive, since the fit needs both.
    Slices outside the timebase and slices left with no usable reading are dropped.

    Args:
        shot: Shot number.
        ts_time: (n_t,) Thomson sample times [s].
        r_rows: (n_t, n_ch) channel major radii [m].
        z_rows: (n_t, n_ch) channel heights [m].
        te: (n_t, n_ch) electron temperature readings [eV].
        te_error: (n_t, n_ch) their 1-sigma errors [eV].
        ne: (n_t, n_ch) electron density readings [m^-3].
        ne_error: (n_t, n_ch) their 1-sigma errors [m^-3].
        timebase: Uniform 1 kHz timebase of the shot [s].

    Returns:
        Dataset on dims ("idx", "ts_channel") with "time"/"shot" coords.
    """
    ts_time = np.asarray(ts_time, dtype=float)
    in_shot = (ts_time >= timebase[0]) & (ts_time <= timebase[-1])
    channel_data = {}
    for name, values, errors in (
        ("ts_channel_t_e", te, te_error),
        ("ts_channel_n_e", ne, ne_error),
    ):
        values_in_shot = np.asarray(values, dtype=float)[in_shot]
        errors_in_shot = np.asarray(errors, dtype=float)[in_shot]
        with np.errstate(invalid="ignore"):
            usable = (values_in_shot > 0) & (errors_in_shot > 0)
        channel_data[name] = np.where(usable, values_in_shot, np.nan)
        channel_data[f"{name}_error"] = np.where(usable, errors_in_shot, np.nan)
    channel_data["ts_channel_r"] = np.asarray(r_rows, dtype=float)[in_shot]
    channel_data["ts_channel_z"] = np.asarray(z_rows, dtype=float)[in_shot]

    has_te = np.isfinite(channel_data["ts_channel_t_e"])
    has_ne = np.isfinite(channel_data["ts_channel_n_e"])
    keep = (has_te | has_ne).any(axis=1)
    n_empty = int((~keep).sum())
    if n_empty:
        logger.debug(f"Shot {shot}: dropping {n_empty} empty Thomson slices")
    ts_time_kept = ts_time[in_shot][keep]
    n_channels = channel_data["ts_channel_r"].shape[1]
    return xr.Dataset(
        data_vars={
            name: (("idx", "ts_channel"), values[keep])
            for name, values in channel_data.items()
        },
        coords={
            "time": ("idx", ts_time_kept),
            "shot": ("idx", np.repeat(shot, ts_time_kept.size)),
            "ts_channel": np.arange(n_channels),
        },
    )


def hold_onto_grid(
    grid: np.ndarray,
    sample_times: np.ndarray,
    period: float | None = None,
    hold_floor: float = 0.0,
    max_hold_time: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map every grid time onto the sample it takes its values from.

    Each grid time takes the most recent sample at or before it,
    held for at most MAX_HOLD_PERIODS sampling periods, or hold_floor when that is longer,
    so that nothing is carried across a long gap:
    the end of the shot, a diagnostic dropping out, or a stretch the filtering cut away.
    max_hold_time sets the longest hold directly instead, whatever the sampling period.
    A sample within SAMPLE_TIME_TOL after a grid time counts as at it.
    A grid time is fresh when its sample falls in its own grid step (t - grid step, t],
    so each sample is fresh at the first grid time that holds it, on the grid or between grid times.

    Args:
        grid: The shot's 1 kHz timebase [s].
        sample_times: Times of the samples to place on it [s], ascending.
        period: The sampling period to hold for [s]. None takes the median
            spacing of sample_times, which is right when they are every
            sample there is, and wrong when they are a windowed subset.
        hold_floor: The hold reaches at least this far [s].
        max_hold_time: Longest hold [s], replaces MAX_HOLD_PERIODS and hold_floor when given.

    Returns:
        (sample_index, fresh): sample_index[i] is the index of the sample
        that grid time i draws from, -1 where it draws from none, and
        fresh[i] marks the grid times whose sample falls in their own grid step.
    """
    sample_index = np.full(grid.size, -1, dtype=int)
    fresh = np.zeros(grid.size, dtype=bool)
    if sample_times.size == 0:
        return sample_index, fresh

    # float64, since a float32 grid time can sit just below the sample at the same millisecond
    grid_float64 = grid.astype(np.float64)
    sample_times_float64 = sample_times.astype(np.float64)
    grid_steps = np.diff(grid_float64)
    # A one-point grid has no step, so its sample is fresh wherever it lies before it
    grid_step = float(np.median(grid_steps)) if grid_steps.size else np.inf
    # Index of the last sample at or before each grid time
    previous_sample = (
        np.searchsorted(
            sample_times_float64, grid_float64 + SAMPLE_TIME_TOL, side="right"
        )
        - 1
    )
    has_previous = previous_sample >= 0
    previous_sample_clipped = np.clip(previous_sample, 0, None)
    age = grid_float64 - sample_times_float64[previous_sample_clipped]
    fresh = has_previous & (age < grid_step - SAMPLE_TIME_TOL)
    if max_hold_time is not None:
        max_hold = max_hold_time
    else:
        # One sample on its own has no period to hold for,
        # so it only fills the grid step it sits on
        if period is None:
            sample_spacing = (
                np.diff(sample_times_float64) if sample_times.size > 1 else grid_steps
            )
            period = float(np.median(sample_spacing))
        max_hold = max(MAX_HOLD_PERIODS * period, hold_floor)
    still_held = has_previous & (age <= max_hold)
    sample_index[still_held] = previous_sample[still_held]
    return sample_index, fresh


def signal_on_grid(
    source_times: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    hold_floor: float = 0.0,
) -> np.ndarray:
    """Place a 0D signal on the grid causally, so no grid value draws on a later sample.

    A source sampled faster than the grid is averaged over each grid step (_window_mean_on_grid).
    A slower one is held forward from its last sample (_held_on_grid).
    Only finite samples count.
    The source's period is the median spacing of its finite samples,
    so a fast clock populated only at a slower cadence is held on that cadence.
    Fewer than two finite samples have no period, and give all NaN.

    Args:
        source_times: (n_source,) ascending sample times of the source [s].
        values: (n_source,) the signal at those times, NaN where missing.
        grid: The shot's 1 kHz timebase [s].
        hold_floor: A slower source holds at least this long [s], for a record that often skips samples.

    Returns:
        (n_grid,) the signal on the grid, NaN where it has no value.
    """
    mask_finite = np.isfinite(values)
    if mask_finite.sum() < 2:
        return np.full(grid.size, np.nan)
    times_finite = source_times[mask_finite]
    values_finite = values[mask_finite]
    source_steps = np.diff(times_finite)
    source_period = float(np.median(source_steps))
    grid_float64 = grid.astype(np.float64)
    grid_steps = np.diff(grid_float64)
    grid_step = float(np.median(grid_steps))
    if source_period < grid_step - SAMPLE_TIME_TOL:
        return _window_mean_on_grid(
            times_finite, values_finite, grid_float64, grid_step
        )
    return _held_on_grid(times_finite, values_finite, grid_float64, hold_floor)


def _held_on_grid(
    source_times: np.ndarray, values: np.ndarray, grid: np.ndarray, hold_floor: float
) -> np.ndarray:
    """Each grid time takes the last sample at or before it (hold_onto_grid).

    A sample is held for at most MAX_HOLD_PERIODS of the median sample spacing, or hold_floor when that is longer,
    so a longer gap in the source stays NaN.

    Args:
        source_times: (n_source,) ascending finite sample times [s], at least two.
        values: (n_source,) the samples.
        grid: (n_grid,) the timebase [s].
        hold_floor: The hold reaches at least this far [s].

    Returns:
        (n_grid,) the held signal, NaN where nothing is held.
    """
    sample_index, _ = hold_onto_grid(grid, source_times, hold_floor=hold_floor)
    return _take_held(values, sample_index)


def _take_held(values: np.ndarray, held_index: np.ndarray) -> np.ndarray:
    """The samples each grid time holds, along the last axis.

    Args:
        values: (..., n_source) the samples.
        held_index: (n_grid,) the sample each grid time holds, -1 for none (hold_onto_grid).

    Returns:
        (..., n_grid) the held values, NaN where nothing is held.
    """
    mask_held = held_index >= 0
    held_shape = (*values.shape[:-1], held_index.size)
    values_held = np.full(held_shape, np.nan)
    values_held[..., mask_held] = values[..., held_index[mask_held]]
    return values_held


def _window_mean_on_grid(
    source_times: np.ndarray, values: np.ndarray, grid: np.ndarray, grid_step: float
) -> np.ndarray:
    """Each grid time t takes the mean of the samples in (t - grid_step, t].

    A sample within SAMPLE_TIME_TOL after a grid time counts as at it, as in hold_onto_grid.

    Args:
        source_times: (n_source,) ascending finite sample times [s].
        values: (n_source,) the samples.
        grid: (n_grid,) the uniform timebase [s], float64.
        grid_step: Its step [s].

    Returns:
        (n_grid,) the window means, NaN where a window holds no sample.
    """
    first_window_start = grid[0] - grid_step
    window_edges = np.concatenate([[first_window_start], grid])
    window_index = (
        np.searchsorted(window_edges, source_times - SAMPLE_TIME_TOL, side="left") - 1
    )
    mask_on_grid = (window_index >= 0) & (window_index < grid.size)
    window_index_on_grid = window_index[mask_on_grid]
    values_in_windows = values[mask_on_grid]
    window_sums = np.bincount(
        window_index_on_grid, weights=values_in_windows, minlength=grid.size
    )
    window_counts = np.bincount(window_index_on_grid, minlength=grid.size)
    window_means = np.full(grid.size, np.nan)
    mask_sampled = window_counts > 0
    window_means[mask_sampled] = window_sums[mask_sampled] / window_counts[mask_sampled]
    return window_means


def injected_power_on_grid(
    record_times: np.ndarray, power: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """An injected heating power record placed on the grid (signal_on_grid), 0 outside the record.

    A record of fewer than two samples, as some MAST and TCV shots carry, is a system that did not run, 0 throughout.

    Args:
        record_times: (n_record,) ascending sample times of the record [s].
        power: (n_record,) the power, in the record's units.
        grid: (n_grid,) the shot's 1 kHz timebase [s].

    Returns:
        (n_grid,) the power on the grid.
    """
    if record_times.size < 2:
        return np.zeros(grid.size)
    power_on_grid = signal_on_grid(record_times, power, grid)
    mask_outside_record = (grid < record_times[0]) | (grid > record_times[-1])
    power_on_grid[mask_outside_record] = 0.0
    return power_on_grid


def _boxcar_samples(window: float, dt: float) -> int:
    """Count the samples of a centered boxcar, an odd count so it stays centered on the present sample.

    Args:
        window: Width of the boxcar [s].
        dt: The sample spacing [s].

    Returns:
        window / dt rounded, one more when that is even.
    """
    n_samples = max(1, round(window / dt))
    if n_samples % 2 == 0:
        n_samples += 1
    return n_samples


def centered_boxcar_mean(values: np.ndarray, window: float, dt: float) -> np.ndarray:
    """Smooth a uniformly sampled signal with a boxcar centered on each sample, along the last axis.

    The boxcar spans an odd number of samples, so it stays centered on the present one.
    NaN samples are skipped, and near the ends and around NaNs it averages over the samples present.

    Args:
        values: (..., n) the signal, uniformly sampled along its last axis.
        window: Width of the boxcar [s].
        dt: The sample spacing [s].

    Returns:
        (..., n) the smoothed signal, NaN only where the whole window is.
    """
    n_samples = _boxcar_samples(window, dt)
    signal = xr.DataArray(values)
    last_dim = signal.dims[-1]
    smoothed = signal.rolling({last_dim: n_samples}, center=True, min_periods=1).mean()
    return smoothed.values


def smoothed_power(values: np.ndarray) -> np.ndarray:
    """Smooth a power on the uniform grid with the centered POWER_SMOOTHING_WINDOW boxcar applied twice.

    The kernel is a triangle twice the window wide at its base.
    It draws on samples up to one window later, so the result is not causal.
    A NaN sample stays NaN, so a gap in the record stays a gap for the filters.

    Args:
        values: (n,) the power on the uniform UNIFORM_TIMEBASE_DT grid.

    Returns:
        (n,) the smoothed power.
    """
    smoothed_once = centered_boxcar_mean(
        values, POWER_SMOOTHING_WINDOW, UNIFORM_TIMEBASE_DT
    )
    smoothed_twice = centered_boxcar_mean(
        smoothed_once, POWER_SMOOTHING_WINDOW, UNIFORM_TIMEBASE_DT
    )
    mask_missing = np.isnan(values)
    smoothed_twice[mask_missing] = np.nan
    return smoothed_twice


def poloidal_field_energy(
    psirz: np.ndarray,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    simagx: np.ndarray,
    sibdry: np.ndarray,
    r_boundary: np.ndarray,
    z_boundary: np.ndarray,
) -> np.ndarray:
    """The poloidal magnetic field energy inside the plasma of each reconstruction [J].

    W_pol = int B_p^2 / (2 mu0) dV with B_p = |grad psi| / R for psi per radian and dV = 2 pi R dR dZ,
    so W_pol = (pi / mu0) int |grad psi|^2 / R dR dZ over the grid points inside the boundary contour with psi_N < 1.
    The gradient is the central difference on the grid.
    A reconstruction with fewer than 3 finite contour points gives NaN.

    Args:
        psirz: (n_t, n_r, n_z) poloidal flux per radian [Wb/rad].
        r_grid: (n_r,) grid major radii [m].
        z_grid: (n_z,) grid heights [m].
        simagx: (n_t,) psi at the magnetic axis.
        sibdry: (n_t,) psi at the boundary.
        r_boundary: (n_t, n_bdry) boundary contour major radii [m], NaN padded.
        z_boundary: (n_t, n_bdry) boundary contour heights [m], NaN padded.

    Returns:
        (n_t,) the energy [J].
    """
    r_grid = np.asarray(r_grid, dtype=float)
    z_grid = np.asarray(z_grid, dtype=float)
    psirz = np.asarray(psirz, dtype=float)
    simagx = np.asarray(simagx, dtype=float)
    sibdry = np.asarray(sibdry, dtype=float)
    dpsi_dr, dpsi_dz = np.gradient(psirz, r_grid, z_grid, axis=(1, 2))
    grad_psi_squared = dpsi_dr**2 + dpsi_dz**2
    r_mesh, z_mesh = np.meshgrid(r_grid, z_grid, indexing="ij")
    grid_points = np.column_stack([r_mesh.ravel(), z_mesh.ravel()])
    integrand = grad_psi_squared / r_mesh
    r_step = float(np.median(np.diff(r_grid)))
    z_step = float(np.median(np.diff(z_grid)))
    cell_area = r_step * z_step
    psi_range = sibdry - simagx
    with np.errstate(invalid="ignore", divide="ignore"):
        psi_n = (psirz - simagx[:, None, None]) / psi_range[:, None, None]
    energy = np.full(psirz.shape[0], np.nan)
    for index in range(psirz.shape[0]):
        mask_contour = np.isfinite(r_boundary[index]) & np.isfinite(z_boundary[index])
        if mask_contour.sum() < 3:
            continue
        contour = np.column_stack(
            [r_boundary[index][mask_contour], z_boundary[index][mask_contour]]
        )
        inside_contour = PolygonPath(contour).contains_points(grid_points)
        inside = inside_contour.reshape(r_mesh.shape) & (psi_n[index] < 1.0)
        energy[index] = np.pi / mu_0 * np.sum(integrand[index][inside]) * cell_area
    return energy


def lcfs_voltage(times: np.ndarray, sibdry: np.ndarray, cocos: int) -> np.ndarray:
    """The loop voltage at the LCFS, sigma_Bp 2 pi dpsi_boundary/dt, from consecutive reconstructions.

    psi is per radian, so 2 pi psi is the poloidal flux through the boundary.
    The COCOS sign of psi (sigma_bp) makes current V_loop positive while the plasma is driven.
    A backward difference, so no sample draws on a later one, and the first sample is NaN.

    Args:
        times: (n,) ascending reconstruction times [s].
        sibdry: (n,) psi at the boundary [Wb/rad].
        cocos: The COCOS index of the reconstructions.

    Returns:
        (n,) the voltage [V].
    """
    dpsi = np.diff(np.asarray(sibdry, dtype=float), prepend=np.nan)
    dt = np.diff(np.asarray(times, dtype=float), prepend=np.nan)
    return sigma_bp(cocos) * 2.0 * np.pi * dpsi / dt


def poloidal_energy_rate_on_grid(
    w_pol_at_reconstructions: np.ndarray, usable: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """dW_pol/dt on the grid, averaged over a centered POLOIDAL_ENERGY_RATE_WINDOW boxcar.

    The backward difference between consecutive usable reconstructions is held until the next one
    (values_held_from_usable), then averaged, so a step in W_pol is spread over the window rather than one interval.
    NaN before the second usable reconstruction.

    Args:
        w_pol_at_reconstructions: (n_t,) the poloidal field energy at the usable reconstructions [J], NaN elsewhere.
        usable: (n_t,) True at the usable reconstructions (usable_reconstructions).
        grid: (n_t,) the shot's 1 kHz timebase [s].

    Returns:
        (n_t,) dW_pol/dt [W].
    """
    reconstructed = np.flatnonzero(usable)
    reconstruction_times = grid[reconstructed]
    w_pol = w_pol_at_reconstructions[reconstructed]
    dw_pol = np.diff(w_pol, prepend=np.nan)
    dt = np.diff(reconstruction_times, prepend=np.nan)
    rate_at_reconstructions = np.full(grid.size, np.nan)
    rate_at_reconstructions[reconstructed] = dw_pol / dt
    rate_held = values_held_from_usable(rate_at_reconstructions, usable, grid)
    rate_averaged = centered_boxcar_mean(
        rate_held, POLOIDAL_ENERGY_RATE_WINDOW, UNIFORM_TIMEBASE_DT
    )
    rate_averaged[np.isnan(rate_held)] = np.nan
    return rate_averaged


# Spans of the dW_pol/dt and power boxcars [ms], each a whole odd number of timebase steps
_POLOIDAL_ENERGY_RATE_SAMPLES = _boxcar_samples(
    POLOIDAL_ENERGY_RATE_WINDOW, UNIFORM_TIMEBASE_DT
)
_POLOIDAL_ENERGY_RATE_SPAN_MS = (
    _POLOIDAL_ENERGY_RATE_SAMPLES * UNIFORM_TIMEBASE_DT * 1e3
)
_POWER_SMOOTHING_SAMPLES = _boxcar_samples(POWER_SMOOTHING_WINDOW, UNIFORM_TIMEBASE_DT)
_POWER_SMOOTHING_SPAN_MS = _POWER_SMOOTHING_SAMPLES * UNIFORM_TIMEBASE_DT * 1e3
POWER_OHM_DESCRIPTION = (
    "Ohmic heating power Ip V_loop - dW_pol/dt from the equilibrium reconstruction alone (ohmic_power_on_grid): "
    "V_loop = sigma_Bp 2 pi dpsi_boundary/dt at the LCFS, W_pol the poloidal field energy inside the boundary "
    "integrated from psirz, Ip the reconstructed current, backward differences between consecutive usable reconstructions, "
    "held from the last usable reconstruction until the next, "
    f"dW_pol/dt averaged over a centered {_POLOIDAL_ENERGY_RATE_SPAN_MS:.0f} ms boxcar, "
    f"then smoothed by a centered {_POWER_SMOOTHING_SPAN_MS:.0f} ms boxcar applied twice (non-causal), clipped at 0"
)


def ohmic_power_on_grid(ds_shot: xr.Dataset, usable: np.ndarray) -> np.ndarray:
    """P_oh on one shot's 1 kHz grid from its GEQDSK block alone, the same way on every device.

    Ip V_loop and dW_pol/dt come from the usable reconstructions of the block's own psirz, sibdry and current
    (lcfs_voltage, poloidal_field_energy), each held from the last usable reconstruction until the next
    like every equilibrium signal (values_held_from_usable).
    dW_pol/dt is averaged over POLOIDAL_ENERGY_RATE_WINDOW first (poloidal_energy_rate_on_grid),
    and their difference is smoothed non-causally (smoothed_power), as power_radiated is.
    NaN before the second usable reconstruction, the first a backward difference can be taken at.

    Args:
        ds_shot: One shot's standardized dataset on its time dimension alone,
            with the GEQDSK block on the grid and the "cocos" attribute.
        usable: (n_t,) True at the usable reconstructions (usable_reconstructions).

    Returns:
        (n_t,) the ohmic power [W].
    """
    times = np.asarray(ds_shot[TIME_COORD].values, dtype=float)
    reconstructed = np.flatnonzero(usable)
    if reconstructed.size < 2:
        return np.full(times.size, np.nan)
    block = ds_shot.isel({TIME_COORD: reconstructed})
    psirz = block["psirz"].transpose(TIME_COORD, "r_grid", "z_grid").values
    r_boundary = block["rbdry"].transpose(TIME_COORD, ...).values
    z_boundary = block["zbdry"].transpose(TIME_COORD, ...).values
    simagx = block["simagx"].values
    sibdry = block["sibdry"].values
    w_pol = poloidal_field_energy(
        psirz,
        block["r_grid"].values,
        block["z_grid"].values,
        simagx,
        sibdry,
        r_boundary,
        z_boundary,
    )
    reconstruction_times = times[reconstructed]
    v_loop = lcfs_voltage(reconstruction_times, sibdry, ds_shot.attrs["cocos"])
    # current and v_loop share the reconstruction's sign convention, so their product is positive while driven
    power_ip_v_loop = block["current"].values * v_loop
    power_ip_v_loop_at_reconstructions = np.full(times.size, np.nan)
    power_ip_v_loop_at_reconstructions[reconstructed] = power_ip_v_loop
    power_ip_v_loop_held = values_held_from_usable(
        power_ip_v_loop_at_reconstructions, usable, times
    )
    w_pol_at_reconstructions = np.full(times.size, np.nan)
    w_pol_at_reconstructions[reconstructed] = w_pol
    dw_pol_dt = poloidal_energy_rate_on_grid(w_pol_at_reconstructions, usable, times)
    p_ohm_held = power_ip_v_loop_held - dw_pol_dt
    return smoothed_power(p_ohm_held)


def normalized_beta(energy_mhd, volume, minor_radius, b0, ip):
    """Normalized toroidal beta as IMAS defines it, from a reconstruction's stored energy and volume.

    beta_tor = 2 mu0 <p> / b0^2 with the volume-averaged pressure <p> = 2 energy_mhd / (3 volume),
    since energy_mhd = 3/2 int p dV.
    beta_tor_norm = 100 beta_tor a |b0| / |ip|[MA].
    b0 is the vacuum field at the fixed r0, not at the geometric axis as EFIT's betan takes it,
    a factor R_geo / r0 apart, large on MAST and small on the other devices.

    Args:
        energy_mhd: Stored energy, 3/2 the volume integral of the pressure [J].
        volume: Plasma volume inside the boundary [m^3].
        minor_radius: Minor radius of the boundary [m].
        b0: Vacuum toroidal field at r0 [T], either sign.
        ip: Plasma current [A], either sign.

    Returns:
        beta_tor_norm [percent m T / MA], shaped like the broadcast inputs.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        pressure_mean = 2.0 * energy_mhd / (3.0 * volume)
        b0_magnitude = abs(b0)
        beta_tor = 2.0 * mu_0 * pressure_mean / b0_magnitude**2
        ip_magnitude_ma = abs(ip) / 1e6
        return 100.0 * beta_tor * minor_radius * b0_magnitude / ip_magnitude_ma


def energy_mhd_from_normalized_beta(beta_tor_norm, volume, minor_radius, b0, ip):
    """The stored energy that gives a normalized beta, the inverse of normalized_beta.

    energy_mhd = 3/2 <p> volume with <p> = beta_tor b0^2 / (2 mu0)
    and beta_tor = beta_tor_norm |ip|[MA] / (100 a |b0|).
    Builtin abs, so jax arrays pass through under jit.

    Args:
        beta_tor_norm: Normalized beta [percent m T / MA].
        volume: Plasma volume inside the boundary [m^3].
        minor_radius: Minor radius of the boundary [m].
        b0: Vacuum toroidal field at r0 [T], either sign.
        ip: Plasma current [A], either sign.

    Returns:
        energy_mhd [J], shaped like the broadcast inputs.
    """
    b0_magnitude = abs(b0)
    ip_magnitude_ma = abs(ip) / 1e6
    beta_tor = beta_tor_norm * ip_magnitude_ma / (100.0 * minor_radius * b0_magnitude)
    pressure_mean = beta_tor * b0_magnitude**2 / (2.0 * mu_0)
    return 1.5 * pressure_mean * volume


def greenwald_density(ip, minor_radius):
    """Compute the Greenwald density n_GW = Ip / (pi a^2), with n_GW in 1e20 m^-3 for Ip in MA and a in m.

    Args:
        ip: Plasma current [A], either sign.
        minor_radius: Minor radius [m].

    Returns:
        n_GW [m^-3], shaped like the broadcast inputs.
    """
    ip_magnitude = abs(ip)
    ip_magnitude_ma = ip_magnitude / 1e6
    return 1e20 * ip_magnitude_ma / (np.pi * minor_radius**2)


def greenwald_fraction(ip, minor_radius, n_e_line_average):
    """Line-averaged density over the Greenwald density (greenwald_density).

    Args:
        ip: Plasma current [A], either sign.
        minor_radius: Minor radius [m].
        n_e_line_average: Line-averaged electron density [m^-3].

    Returns:
        The Greenwald fraction, shaped like the broadcast inputs.
    """
    n_greenwald = greenwald_density(ip, minor_radius)
    return n_e_line_average / n_greenwald


def end_of_shot_index(
    ip_magnitude: np.ndarray,
    times: np.ndarray,
    ip_min: float,
    end_margin: float,
    reconstruction_usable: np.ndarray,
) -> int | None:
    """Index of the first grid time the end-of-shot cut removes.

    The plasma ends at the last grid time with |ip| at or above ip_min, at or before the last usable reconstruction.
    ip is the reconstruction current held from the usable reconstructions,
    so past the last one it repeats a value the reconstructions of the current quench did not confirm.
    Everything after end_margin before that end is cut, to leave out the termination, often a disruption.
    The margin is counted in grid steps, so float round-off in the times never moves the cut.

    Args:
        ip_magnitude: (n_t,) |ip| on the uniform grid [A], NaN where unknown.
        times: (n_t,) the grid [s].
        ip_min: The ip min_filter threshold [A].
        end_margin: Margin before the end of the plasma [s].
        reconstruction_usable: (n_t,) True at the usable reconstructions (usable_reconstructions).

    Returns:
        The index, or None when |ip| never reaches ip_min at or before the last usable reconstruction.
    """
    if not reconstruction_usable.any():
        return None
    indices_usable = np.flatnonzero(reconstruction_usable)
    index_last_usable = indices_usable[-1]
    grid_index = np.arange(times.size)
    mask_reconstructed = grid_index <= index_last_usable
    with np.errstate(invalid="ignore"):
        mask_plasma = mask_reconstructed & (ip_magnitude >= ip_min)
    if not mask_plasma.any():
        return None
    last_plasma_idx = int(np.flatnonzero(mask_plasma)[-1])
    grid_steps = np.diff(times)
    margin_steps = round(end_margin / float(np.median(grid_steps)))
    return last_plasma_idx - margin_steps + 1


def kept_segments(keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the runs of kept samples.

    Args:
        keep: Mask over the uniform 1 kHz grid.

    Returns:
        (starts, ends): the index of each run's first sample and one past its last.
    """
    # Pad with False on both sides so a run touching either end still has an edge
    keep_padded = np.concatenate(([False], keep, [False]))
    edges = np.diff(keep_padded.astype(np.int8))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def keep_best_segment(
    keep: np.ndarray,
    times: np.ndarray,
    mask_profile: np.ndarray | None = None,
    min_length: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    """Clear every run of kept samples but the one the store should hold.

    Runs at least min_length long come first, so a short run cannot displace one that passes min_pulse_length.
    Among those the run with the most profile samples wins, since a run without profiles fits no profile,
    then the longest, so without profile samples this keeps the longest run.
    A run is measured from its first to its last sample, the same way kept_span measures the one left,
    so a run of n samples on the 1 kHz grid is n - 1 milliseconds long.
    Like kept_span it is rounded to whole steps of the uniform timebase (TIMEBASE_DECIMALS).
    The earliest of equally ranked runs is kept.

    Args:
        keep: Mask over times, True where the sample survived the filters. Not modified.
        times: The shot's timebase [s].
        mask_profile: Mask over times, True at the profile samples (profile_sample_mask). None counts none.
        min_length: Length [s] a run needs to rank above every shorter one.

    Returns:
        The mask with only the best run left, and the lengths [s] of the runs cleared.
    """
    keep = np.asarray(keep, dtype=bool)
    keep_best = np.zeros(keep.size, dtype=bool)
    starts, ends = kept_segments(keep)
    if starts.size == 0:
        return keep_best, []
    times_run_end = times[ends - 1].astype(np.float64)
    times_run_start = times[starts].astype(np.float64)
    run_spans = times_run_end - times_run_start
    run_lengths = np.round(run_spans, TIMEBASE_DECIMALS)
    if mask_profile is None:
        mask_profile = np.zeros(keep.size, dtype=bool)
    profile_samples_so_far = np.concatenate(([0], np.cumsum(mask_profile)))
    run_profile_samples = profile_samples_so_far[ends] - profile_samples_so_far[starts]
    mask_long_enough = run_lengths >= min_length
    # lexsort ranks by its last key first, and argmax takes the first of equal maxima after negating the order
    rank_order = np.lexsort(
        (-np.arange(starts.size), run_lengths, run_profile_samples, mask_long_enough)
    )
    best = int(rank_order[-1])
    keep_best[starts[best] : ends[best]] = True
    dropped_lengths = np.delete(run_lengths, best)
    return keep_best, dropped_lengths.tolist()


# The profile readings of each source and their channel dim: raw Thomson channels, or DIII-D IDA slices
PROFILE_READINGS = (
    (("ts_channel_t_e", "ts_channel_n_e"), "ts_channel"),
    (("ida_t_e", "ida_n_e"), "ida_point"),
)


def profile_sample_mask(ds: xr.Dataset) -> np.ndarray:
    """Mark the grid times that carry a measured profile, a Thomson sample or a DIII-D IDA slice.

    Args:
        ds: One shot's dataset on its time dimension alone, with standardized names.

    Returns:
        (n_t,) True where any channel of any profile reading is finite.
    """
    mask_profile = np.zeros(ds.sizes[TIME_COORD], dtype=bool)
    for readings, channel_dim in PROFILE_READINGS:
        for reading in readings:
            if reading not in ds:
                continue
            mask_reading = ds[reading].notnull().any(dim=channel_dim)
            mask_profile |= mask_reading.transpose(TIME_COORD).values
    return mask_profile


def kept_span(keep: np.ndarray, times: np.ndarray) -> float:
    """Time from the first to the last kept sample, for the min_pulse_length gate.

    The float32 grid puts a span up to a few 1e-7 s off its whole milliseconds,
    which would decide a segment exactly min_pulse_length long either way,
    so the span is rounded to whole steps of the uniform timebase (TIMEBASE_DECIMALS).

    Args:
        keep: Mask over times, True where the sample survived the filters.
        times: The shot's timebase [s].

    Returns:
        The span [s], 0 when fewer than two samples are kept.
    """
    keep = np.asarray(keep, dtype=bool)
    kept_times = times[keep]
    if kept_times.size < 2:
        return 0.0
    time_first = float(kept_times[0])
    time_last = float(kept_times[-1])
    span = time_last - time_first
    return round(span, TIMEBASE_DECIMALS)


def absent_heating_powers(template, names: tuple[str, ...]) -> dict:
    """Zero power records for the heating systems a device does not have, 0 at every grid time.

    Args:
        template: A signal on the grid, an array or DataArray, for its shape and dims alone.
        names: The store names of the absent heating powers.

    Returns:
        {name: zeros shaped like template} for each name, a DataArray without attributes for a DataArray template.
    """
    if isinstance(template, xr.DataArray):
        power_zero = xr.zeros_like(template, dtype=float)
        power_zero.attrs = {}
    else:
        power_zero = np.zeros(np.shape(template))
    return {name: power_zero.copy() for name in names}


def usable_psi_ranges(simagx: np.ndarray, sibdry: np.ndarray) -> np.ndarray:
    """Whether each reconstruction's axis and boundary psi are finite and more than MIN_PSI_RANGE apart.

    Args:
        simagx: (n,) psi at the magnetic axis.
        sibdry: (n,) psi at the boundary.

    Returns:
        (n,) True where the psi range can normalize psi.
    """
    psi_range = sibdry - simagx
    return np.isfinite(psi_range) & (np.abs(psi_range) > MIN_PSI_RANGE)


def usable_reconstructions(ds: xr.Dataset) -> np.ndarray:
    """Mark the times that carry a reconstruction the Thomson mapping and the stores can use.

    A reconstruction is usable when its axis and boundary psi are finite and meaningfully different,
    its whole psirz is finite, and its q profile gives a Phi_N map (phi_n_map).
    The map takes an infinite q at the LCFS, as a diverted reconstruction gives, but no NaN.

    Args:
        ds: One shot's dataset with the GEQDSK block on its time axis.

    Returns:
        (n_t,) boolean mask over the time axis, False where nothing was reconstructed.
    """
    if "shot" in ds.dims:
        ds = ds.squeeze("shot", drop=True)
    simagx = ds["simagx"].transpose("time").values
    sibdry = ds["sibdry"].transpose("time").values
    psi_range_usable = usable_psi_ranges(simagx, sibdry)
    qpsi = ds["qpsi"].transpose("time", "psi_idx").values
    psirz_finite = (
        np.isfinite(ds["psirz"]).all(("r_grid", "z_grid")).transpose("time").values
    )
    psi_n_grid = geqdsk_psi_n_grid(qpsi.shape[1])
    q_mappable = mappable_q_profiles(psi_n_grid, qpsi)
    return psi_range_usable & q_mappable & psirz_finite


def values_held_from_usable(
    values: np.ndarray, usable: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """Hold values forward from the usable reconstructions, with no limit.

    Each grid time takes the values at the last usable reconstruction at or before it, however long ago,
    so they change only where a usable reconstruction lands and are NaN before the first.
    Every other value, an unusable reconstruction's included, is dropped.

    Args:
        values: (..., n_t) values on the grid, a reconstruction's at the grid time it lands on.
        usable: (n_t,) True at the usable reconstructions (usable_reconstructions).
        grid: (n_t,) the shot's 1 kHz timebase [s].

    Returns:
        (..., n_t) the held values.
    """
    reconstructed = np.flatnonzero(usable)
    reconstruction_times = grid[reconstructed]
    reconstruction_index, _ = hold_onto_grid(
        grid, reconstruction_times, max_hold_time=np.inf
    )
    values_at_reconstructions = values[..., reconstructed]
    return _take_held(values_at_reconstructions, reconstruction_index)


def hold_from_usable_reconstructions(
    ds: xr.Dataset,
    usable: np.ndarray,
    names: tuple[str, ...] = EQUILIBRIUM_0D_SIGNALS,
) -> xr.Dataset:
    """Hold signals taken from the reconstruction from the last usable one, with no limit.

    See values_held_from_usable.

    Args:
        ds: One shot's standardized dataset on its 1 kHz grid. Modified in place.
        usable: (n_t,) True at the usable reconstructions (usable_reconstructions).
        names: The signals to hold, EQUILIBRIUM_0D_SIGNALS unless a device holds more.
            Signals ds lacks are skipped.

    Returns:
        The same dataset.
    """
    grid = np.asarray(ds[TIME_COORD].values, dtype=float)
    for name in names:
        if name not in ds:
            continue
        signal = ds[name].transpose(..., TIME_COORD)
        values_held = values_held_from_usable(signal.values, usable, grid)
        ds[name] = signal.copy(data=values_held.astype(signal.dtype))
    return ds


def reconstruction_clock_period(ds: xr.Dataset, grid: np.ndarray) -> float:
    """Median spacing of a shot's reconstructions, the unusable ones included.

    The Thomson mapping's reach and the stores' equilibrium hold both run on this clock,
    so dropping an unusable reconstruction (usable_reconstructions) stretches neither.
    A lone reconstruction has no spacing of its own, so the grid step stands in,
    and a one-sample grid has none either, giving 0.

    Args:
        ds: One shot's dataset with the GEQDSK block on its time axis.
        grid: The times of that axis [s].

    Returns:
        The period [s].
    """
    if "shot" in ds.dims:
        ds = ds.squeeze("shot", drop=True)
    simagx = ds["simagx"].transpose("time").values
    clock_times = grid[np.isfinite(simagx)]
    if clock_times.size > 1:
        clock_steps = np.diff(clock_times)
    elif grid.size > 1:
        clock_steps = np.diff(grid)
    else:
        return 0.0
    return float(np.median(clock_steps))


def geqdsk_psi_n_grid(num_psi: int) -> np.ndarray:
    """The psi_N grid of a GEQDSK profile such as qpsi, uniform from 0 at the axis to 1 at the LCFS by the format's definition.

    Args:
        num_psi: Number of points of the profile.

    Returns:
        (num_psi,) psi_N grid.
    """
    return np.linspace(0.0, 1.0, num_psi)


def cumulative_q_integral(psi_n_grid: np.ndarray, qpsi: np.ndarray) -> np.ndarray:
    """Integrate the safety factor over normalized poloidal flux, outward from the axis, by Simpson's rule.

    The toroidal flux is phi = integral q dpsi,
    so this is phi in units of (psi_boundary - psi_axis),
    and dividing it by its last value gives the normalized toroidal flux Phi_N.

    Args:
        psi_n_grid: (n_psi,) increasing psi_N grid, 0 at the axis.
        qpsi: (..., n_psi) safety factor on psi_n_grid.

    Returns:
        (..., n_psi) integral of q dpsi_N from 0 to each grid point, starting at 0.
    """
    return cumulative_simpson(qpsi, x=psi_n_grid, initial=0.0)


def _q_tail_integral(
    psi_n_from: np.ndarray | float,
    psi_n_to: np.ndarray | float,
    q_offset: float,
    q_log_slope: float,
) -> np.ndarray | float:
    """Integral of q = q_offset - q_log_slope ln(1 - psi_N) over psi_N, finite up to psi_N = 1.

    The antiderivative of -ln(1 - psi_N) is (1 - psi_N) ln(1 - psi_N) - (1 - psi_N),
    and xlogy keeps it 0 at psi_N = 1.

    Args:
        psi_n_from: Lower limit.
        psi_n_to: Upper limit, any shape broadcasting with psi_n_from.
        q_offset: q_offset of the tail.
        q_log_slope: q_log_slope of the tail.

    Returns:
        The integral, shaped like the broadcast limits.
    """
    one_minus_from = 1.0 - psi_n_from
    one_minus_to = 1.0 - psi_n_to
    antiderivative_from = q_offset * psi_n_from + q_log_slope * (
        xlogy(one_minus_from, one_minus_from) - one_minus_from
    )
    antiderivative_to = q_offset * psi_n_to + q_log_slope * (
        xlogy(one_minus_to, one_minus_to) - one_minus_to
    )
    return antiderivative_to - antiderivative_from


@dataclass(frozen=True)
class PhiNMap:
    """Phi_N(psi_N) of one equilibrium, built by phi_n_map.

    Phi_N is the integral of |q| over psi_N, normalized to 1 at the LCFS.
    Inside the last surface of finite q the integral is Simpson's rule over the surfaces,
    interpolated between them by a cubic Hermite spline whose slope is q itself,
    so dPhi_N/dpsi_N stays continuous and gradients have no kinks at the surfaces.
    From there to the LCFS it is the analytic integral of the logarithmic q tail,
    zero width when q is finite at the LCFS.
    Outside the LCFS Phi_N continues linearly in psi_N with sol_slope.
    """

    q_integral_spline: CubicHermiteSpline
    psi_n_join: float  # last surface of finite q, 1 when q is finite at the LCFS
    q_integral_join: float  # integral of |q| from the axis to psi_n_join
    q_offset: float  # q_offset of the tail, 0 when q is finite at the LCFS
    q_log_slope: float  # q_log_slope of the tail, 0 when q is finite at the LCFS
    q_integral_total: float  # integral of |q| from the axis to the LCFS
    sol_slope: float  # dPhi_N/dpsi_N outside the LCFS

    def phi_n(self, psi_n: np.ndarray) -> np.ndarray:
        """Phi_N at psi_N, any shape, NaN where psi_n is.

        psi_N below 0, which interpolation can give next to the axis, maps to 0.

        Args:
            psi_n: Normalized poloidal flux.

        Returns:
            Phi_N shaped like psi_n, exactly 1 at the LCFS.
        """
        psi_n_clipped = np.maximum(psi_n, 0.0)
        psi_n_inside = np.minimum(psi_n_clipped, 1.0)
        psi_n_interior = np.minimum(psi_n_inside, self.psi_n_join)
        q_integral_interior = self.q_integral_spline(psi_n_interior)
        q_integral_tail = self.q_integral_join + _q_tail_integral(
            self.psi_n_join, psi_n_inside, self.q_offset, self.q_log_slope
        )
        with np.errstate(invalid="ignore"):
            q_integral = np.where(
                psi_n_inside <= self.psi_n_join, q_integral_interior, q_integral_tail
            )
            phi_n_inside = q_integral / self.q_integral_total
            phi_n_inside = np.where(psi_n_inside == 1.0, 1.0, phi_n_inside)
            phi_n_outside = 1.0 + self.sol_slope * (psi_n_clipped - 1.0)
            return np.where(psi_n_clipped <= 1.0, phi_n_inside, phi_n_outside)

    def psi_n(self, phi_n: np.ndarray) -> np.ndarray:
        """psi_N at Phi_N, the inverse of PhiNMap.phi_n.

        Inside the LCFS Phi_N is inverted by interpolation on a dense table of NUM_INVERSE_POINTS,
        outside it through the linear continuation.

        Args:
            phi_n: Normalized toroidal flux, any shape, NaN where unknown.

        Returns:
            psi_N shaped like phi_n, NaN where phi_n is.
        """
        psi_n_table = np.linspace(0.0, 1.0, NUM_INVERSE_POINTS)
        phi_n_table = self.phi_n(psi_n_table)
        psi_n_inside = np.interp(phi_n, phi_n_table, psi_n_table)
        psi_n_outside = 1.0 + (phi_n - 1.0) / self.sol_slope
        with np.errstate(invalid="ignore"):
            return np.where(phi_n <= 1.0, psi_n_inside, psi_n_outside)


def phi_n_map(
    psi_n_grid: np.ndarray, qpsi: np.ndarray, sol_extension: str
) -> PhiNMap | None:
    """Build the Phi_N(psi_N) map of one equilibrium from its q profile.

    The sign of q cancels in Phi_N, so |q| is integrated once q is known to keep one sign.
    q is infinite on the surfaces of a diverted plasma where it diverges at the LCFS.
    Past the last surface of finite q it is integrated analytically
    as q = a - b ln(1 - psi_N), fit to the Q_TAIL_FIT_SURFACES surfaces inside it.
    Outside the LCFS Phi_N continues linearly in psi_N,
    with the secant slope (1 - Phi_N(SECANT_PSI_N)) / (1 - SECANT_PSI_N)
    or the tangent slope |q(1)| / integral_0^1 |q| dpsi_N,
    where q(1) is the outermost finite q when q diverges.

    Args:
        psi_n_grid: (n_psi,) increasing psi_N grid, 0 at the axis to 1 at the LCFS.
        qpsi: (n_psi,) safety factor on psi_n_grid, infinite where it diverges.
        sol_extension: One of SOL_EXTENSIONS.

    Returns:
        The map, or None when the q profile is unusable:
        a NaN q, a finite q that changes sign, fewer than 2 surfaces of finite q from the axis,
        a diverging q with fewer than Q_TAIL_FIT_SURFACES finite surfaces to fit the tail to,
        a q integral that is not increasing, or a tail fit with q not positive and increasing.

    Raises:
        ValueError: If sol_extension is not one of SOL_EXTENSIONS.
    """
    if sol_extension not in SOL_EXTENSIONS:
        raise ValueError(
            f"sol_extension must be one of {SOL_EXTENSIONS}, got {sol_extension!r}"
        )
    if np.isnan(qpsi).any():
        return None
    mask_q_infinite = np.isinf(qpsi)
    num_q_finite = (
        int(np.argmax(mask_q_infinite)) if mask_q_infinite.any() else qpsi.size
    )
    q_diverges = num_q_finite < qpsi.size
    if num_q_finite < 2 or (q_diverges and num_q_finite < Q_TAIL_FIT_SURFACES):
        return None
    q_finite = qpsi[:num_q_finite]
    if not ((q_finite > 0).all() or (q_finite < 0).all()):
        return None
    psi_n_inside = psi_n_grid[:num_q_finite]
    q_inside = np.abs(q_finite)
    q_integral_inside = cumulative_q_integral(psi_n_inside, q_inside)
    q_integral_steps = np.diff(q_integral_inside)
    if not (q_integral_steps > 0).all():
        return None

    psi_n_join = float(psi_n_inside[-1])
    q_offset, q_log_slope = 0.0, 0.0
    if q_diverges:
        psi_n_fit = psi_n_inside[-Q_TAIL_FIT_SURFACES:]
        q_fit = q_inside[-Q_TAIL_FIT_SURFACES:]
        log_term_fit = -np.log(1.0 - psi_n_fit)
        constant_term_fit = np.ones_like(psi_n_fit)
        design = np.stack([constant_term_fit, log_term_fit], axis=1)
        (q_offset, q_log_slope), *_ = np.linalg.lstsq(design, q_fit, rcond=None)
        log_term_join = -np.log(1.0 - psi_n_join)
        q_at_join = q_offset + q_log_slope * log_term_join
        if q_log_slope <= 0 or q_at_join <= 0:
            return None
    q_integral_join = float(q_integral_inside[-1])
    q_integral_tail = _q_tail_integral(psi_n_join, 1.0, q_offset, q_log_slope)
    q_integral_total = q_integral_join + float(q_integral_tail)
    q_integral_spline = CubicHermiteSpline(psi_n_inside, q_integral_inside, q_inside)

    # The secant slope needs Phi_N inside the LCFS, which does not depend on the slope
    phi_n_mapping_inside = PhiNMap(
        q_integral_spline=q_integral_spline,
        psi_n_join=psi_n_join,
        q_integral_join=q_integral_join,
        q_offset=float(q_offset),
        q_log_slope=float(q_log_slope),
        q_integral_total=q_integral_total,
        sol_slope=np.nan,
    )
    if sol_extension == "secant":
        phi_n_secant_start = phi_n_mapping_inside.phi_n(SECANT_PSI_N)
        sol_slope = (1.0 - float(phi_n_secant_start)) / (1.0 - SECANT_PSI_N)
    else:
        sol_slope = q_inside[-1] / q_integral_total
    return replace(phi_n_mapping_inside, sol_slope=float(sol_slope))


def mappable_q_profiles(psi_n_grid: np.ndarray, qpsi: np.ndarray) -> np.ndarray:
    """Mark the reconstructions whose q profile gives a Phi_N map (phi_n_map).

    Whether a q profile maps does not depend on the SOL extension.

    Args:
        psi_n_grid: (n_psi,) increasing psi_N grid, 0 at the axis to 1 at the LCFS.
        qpsi: (n_eq, n_psi) safety factor of each reconstruction on psi_n_grid, infinite where it diverges.

    Returns:
        (n_eq,) True where the q profile maps.
    """
    mask_mappable = [
        phi_n_map(psi_n_grid, qpsi_slice, "secant") is not None for qpsi_slice in qpsi
    ]
    return np.array(mask_mappable, dtype=bool)


def _geqdsk_phi_n_map(qpsi: np.ndarray, sol_extension: str) -> PhiNMap:
    """phi_n_map of a GEQDSK qpsi, which must be usable (usable_reconstructions).

    Args:
        qpsi: (n_psi,) safety factor on the GEQDSK psi_N grid.
        sol_extension: One of SOL_EXTENSIONS.

    Returns:
        The map.

    Raises:
        ValueError: If the q profile gives no map.
    """
    psi_n_grid = geqdsk_psi_n_grid(qpsi.size)
    phi_n_mapping = phi_n_map(psi_n_grid, qpsi, sol_extension)
    if phi_n_mapping is None:
        raise ValueError("q profile is unusable, see phi_n_map")
    return phi_n_mapping


def rho_tor_norm_from_psi_n(
    psi_n: np.ndarray, qpsi: np.ndarray, sol_extension: str
) -> np.ndarray:
    """Map normalized poloidal flux onto rho_tor_norm through one equilibrium's q profile.

    rho_tor_norm = sqrt(Phi_N), with Phi_N from phi_n_map.

    Args:
        psi_n: Normalized poloidal flux, any shape, NaN where unknown.
        qpsi: (n_psi,) safety factor on the GEQDSK psi_N grid.
        sol_extension: One of SOL_EXTENSIONS.

    Returns:
        rho_tor_norm shaped like psi_n, NaN where psi_n is.
    """
    phi_n_mapping = _geqdsk_phi_n_map(qpsi, sol_extension)
    phi_n = phi_n_mapping.phi_n(psi_n)
    return np.sqrt(phi_n)


def psi_n_from_rho_tor_norm(
    rho_tor_norm: np.ndarray, qpsi: np.ndarray, sol_extension: str
) -> np.ndarray:
    """Map rho_tor_norm back onto normalized poloidal flux, the inverse of rho_tor_norm_from_psi_n.

    Args:
        rho_tor_norm: Any shape, NaN where unknown.
        qpsi: (n_psi,) safety factor on the GEQDSK psi_N grid.
        sol_extension: One of SOL_EXTENSIONS.

    Returns:
        psi_N shaped like rho_tor_norm, NaN where rho_tor_norm is.
    """
    phi_n_mapping = _geqdsk_phi_n_map(qpsi, sol_extension)
    phi_n = np.square(rho_tor_norm)
    return phi_n_mapping.psi_n(phi_n)


def map_ts_channels_to_rho_tor_norm(
    ds_shot: xr.Dataset, sol_extension: str
) -> tuple[np.ndarray, np.ndarray]:
    """Map TS channel (R, Z) positions onto rho_tor_norm per slice.

    Each channel's psi_N is a bilinear interpolation of the equilibrium's psirz at the channel position,
    which rho_tor_norm_from_psi_n maps through that equilibrium's qpsi.

    Only times with at least one finite TS value are mapped.
    The equilibrium is not necessarily reconstructed at each of those times
    (EFIT21 on C-Mod is native 1 kHz, but ANALYSIS runs on a ~20 ms clock),
    so each TS slice maps through the usable reconstruction nearest in time (nearest_usable_reconstructions).
    A slice with no usable reconstruction in reach keeps a NaN row,
    and the fit-staging min-points gate then skips it.
    A channel below psi_N 1 outside that reconstruction's boundary contour sits in a private flux region,
    under an X-point, where the flux labels a cold divertor plasma rather than the core, so it is left unmapped.

    Args:
        ds_shot: One shot's unprocessed dataset with standardized names
            (ts_channel_r/z, ts_channel_t_e/n_e, psirz, simagx, sibdry, qpsi, rbdry, zbdry, r_grid, z_grid).
        sol_extension: How Phi_N continues outside the LCFS, one of SOL_EXTENSIONS.

    Returns:
        (ts_times, rho_tor_norm): the (n_t,) times of the TS slices [s] and the
        (n_t, n_ch) channel rho_tor_norm positions, NaN where the mapping failed.
    """
    if "shot" in ds_shot.dims:
        ds_shot = ds_shot.squeeze("shot", drop=True)

    ts_valid = ds_shot["ts_channel_t_e"].notnull() | ds_shot["ts_channel_n_e"].notnull()
    ts_mask = ts_valid.any(dim="ts_channel").transpose("time").values
    ts_idxs = np.flatnonzero(ts_mask)  # Indices where TS exists
    ts_times = ds_shot["time"].values[ts_idxs]

    # guarantee load has correct array layout with explicit named dimension transpose
    psirz = ds_shot["psirz"].transpose("time", "r_grid", "z_grid").values
    simagx = ds_shot["simagx"].transpose("time").values
    sibdry = ds_shot["sibdry"].transpose("time").values
    qpsi = ds_shot["qpsi"].transpose("time", "psi_idx").values
    ts_r = ds_shot["ts_channel_r"].transpose("time", "ts_channel").values
    ts_z = ds_shot["ts_channel_z"].transpose("time", "ts_channel").values
    rbdry = ds_shot["rbdry"].transpose("time", "boundary_idx").values
    zbdry = ds_shot["zbdry"].transpose("time", "boundary_idx").values
    r_grid = ds_shot["r_grid"].values
    z_grid = ds_shot["z_grid"].values

    eq_index = nearest_usable_reconstructions(ds_shot, ts_times)
    psi_n_rows = np.full((ts_idxs.size, ts_r.shape[1]), np.nan)
    for i, ts_idx in enumerate(ts_idxs):
        eq_idx = int(eq_index[i])
        if eq_idx < 0:
            continue
        psi_range = sibdry[eq_idx] - simagx[eq_idx]
        psi_n_grid = (psirz[eq_idx] - simagx[eq_idx]) / psi_range

        # Channel psi_n at the measured (R, Z)
        # NaN positions or positions off the grid stay NaN.
        interp = RegularGridInterpolator(
            (r_grid, z_grid), psi_n_grid, bounds_error=False, fill_value=np.nan
        )
        channel_positions = np.column_stack([ts_r[ts_idx], ts_z[ts_idx]])
        with np.errstate(invalid="ignore"):
            psi_n_ch = interp(channel_positions)
        private_flux = _private_flux_channels(
            channel_positions, psi_n_ch, rbdry[eq_idx], zbdry[eq_idx]
        )
        psi_n_ch[private_flux] = np.nan
        psi_n_rows[i, :] = psi_n_ch

    rho_tor_norm = rho_tor_norm_rows(psi_n_rows, eq_index, qpsi, sol_extension)
    n_no_equilibrium = int((eq_index < 0).sum())
    if n_no_equilibrium:
        logger.debug(
            f"No usable equilibrium at {n_no_equilibrium} of {ts_idxs.size} TS slices"
        )
    return ts_times, rho_tor_norm


def rho_tor_norm_rows(
    psi_n_rows: np.ndarray,
    eq_index: np.ndarray,
    qpsi: np.ndarray,
    sol_extension: str,
) -> np.ndarray:
    """Map rows of psi_N onto rho_tor_norm, each through the q profile of its own reconstruction.

    Args:
        psi_n_rows: (n_rows, n_points) psi_N of each profile sample, NaN where unknown.
        eq_index: (n_rows,) index of each row's reconstruction along qpsi's time axis,
            -1 for none (nearest_usable_reconstructions).
        qpsi: (n_t, n_psi) q profiles on the GEQDSK psi_N grid.
        sol_extension: How Phi_N continues outside the LCFS, one of SOL_EXTENSIONS.

    Returns:
        (n_rows, n_points) rho_tor_norm, NaN where psi_N is and in the rows with no reconstruction.
    """
    rho_tor_norm = np.full(psi_n_rows.shape, np.nan)
    for i_row, i_eq in enumerate(eq_index):
        if i_eq < 0:
            continue
        rho_tor_norm[i_row] = rho_tor_norm_from_psi_n(
            psi_n_rows[i_row], qpsi[i_eq], sol_extension
        )
    return rho_tor_norm


def _distance_to_contour(points: np.ndarray, contour: np.ndarray) -> np.ndarray:
    """Distance of each point to a closed contour, the nearest of its segments.

    Args:
        points: (n, 2) points (R, Z) [m].
        contour: (n_c, 2) contour vertices, closed back to the first.

    Returns:
        (n,) distances [m].
    """
    segment_start = contour
    segment_end = np.roll(contour, -1, axis=0)
    segment = segment_end - segment_start
    segment_length_squared = np.sum(segment**2, axis=1)
    # A zero-length segment (a repeated vertex) projects every point onto its start
    segment_length_squared = np.maximum(segment_length_squared, np.finfo(float).tiny)
    offset = points[:, np.newaxis, :] - segment_start[np.newaxis, :, :]
    projection = np.sum(offset * segment[np.newaxis, :, :], axis=2)
    fraction = np.clip(projection / segment_length_squared, 0.0, 1.0)
    nearest = (
        segment_start[np.newaxis] + fraction[..., np.newaxis] * segment[np.newaxis]
    )
    separation = points[:, np.newaxis, :] - nearest
    distance_to_segments = np.sqrt(np.sum(separation**2, axis=2))
    return distance_to_segments.min(axis=1)


def _private_flux_channels(
    channel_positions: np.ndarray,
    psi_n_channels: np.ndarray,
    r_boundary: np.ndarray,
    z_boundary: np.ndarray,
) -> np.ndarray:
    """Mark the channels below psi_N 1 that lie outside the boundary contour, in a private flux region.

    A channel within PRIVATE_FLUX_MARGIN of the contour is not marked,
    since the contour polygon cuts inside the curved LCFS and a channel on it reads psi_N just under 1.
    A contour point that is not finite is padding.
    A reconstruction with fewer than 3 contour points marks nothing.

    Args:
        channel_positions: (n_ch, 2) channel (R, Z) [m].
        psi_n_channels: (n_ch,) channel psi_N, NaN where unknown.
        r_boundary: (n_bdry,) boundary contour major radii [m].
        z_boundary: (n_bdry,) boundary contour heights [m].

    Returns:
        (n_ch,) mask of the private flux channels.
    """
    private_flux = np.zeros(psi_n_channels.shape, dtype=bool)
    mask_contour = np.isfinite(r_boundary) & np.isfinite(z_boundary)
    if mask_contour.sum() < 3:
        return private_flux
    contour = np.column_stack([r_boundary[mask_contour], z_boundary[mask_contour]])
    with np.errstate(invalid="ignore"):
        below_separatrix_flux = psi_n_channels < 1.0
    candidates = np.flatnonzero(
        below_separatrix_flux & np.isfinite(channel_positions).all(axis=1)
    )
    if candidates.size == 0:
        return private_flux
    candidate_positions = channel_positions[candidates]
    boundary_polygon = PolygonPath(contour)
    inside = boundary_polygon.contains_points(candidate_positions)
    distance = _distance_to_contour(candidate_positions, contour)
    private_flux[candidates] = ~inside & (distance > PRIVATE_FLUX_MARGIN)
    return private_flux


def nearest_usable_reconstructions(
    ds_shot: xr.Dataset, sample_times: np.ndarray
) -> np.ndarray:
    """Find the reconstruction each profile sample maps through.

    Each sample takes the usable reconstruction (usable_reconstructions) nearest in time,
    accepted within EQ_MATCH_MAX_PERIODS of the reconstruction clock's period.
    The clock counts the unusable reconstructions too,
    so a sample whose nearest reconstruction is unusable can map through a neighbour of it.

    Args:
        ds_shot: One shot's dataset with the GEQDSK block on its time axis.
        sample_times: (n,) sample times [s].

    Returns:
        (n,) index along the time axis of each sample's reconstruction, -1 where none is in reach.
    """
    if "shot" in ds_shot.dims:
        ds_shot = ds_shot.squeeze("shot", drop=True)
    eq_index = np.full(np.size(sample_times), -1, dtype=int)
    usable = usable_reconstructions(ds_shot)
    eq_rows = np.flatnonzero(usable)
    all_times = np.asarray(ds_shot["time"].values, dtype=float)
    eq_times = all_times[eq_rows]
    eq_period = reconstruction_clock_period(ds_shot, all_times)
    eq_tol = EQ_MATCH_MAX_PERIODS * eq_period
    nearest = nearest_in_reach(sample_times, eq_times, eq_tol)
    in_reach = nearest >= 0
    eq_index[in_reach] = eq_rows[nearest[in_reach]]
    return eq_index


def nearest_in_reach(
    sample_times: np.ndarray, reference_times: np.ndarray, max_distance: float
) -> np.ndarray:
    """Find the reference time nearest each sample, if it is within reach.

    Args:
        sample_times: (n,) sample times [s].
        reference_times: (m,) reference times [s], may be empty.
        max_distance: Farthest a sample may sit from its reference [s].

    Returns:
        (n,) index into reference_times of each sample's nearest, -1 where it is farther than max_distance.
    """
    sample_times = np.asarray(sample_times, dtype=float)
    reference_times = np.asarray(reference_times, dtype=float)
    nearest_index = np.full(sample_times.size, -1, dtype=int)
    if reference_times.size == 0:
        return nearest_index
    distance = np.abs(reference_times[np.newaxis, :] - sample_times[:, np.newaxis])
    nearest = np.argmin(distance, axis=1)
    sample_rows = np.arange(sample_times.size)
    nearest_distance = distance[sample_rows, nearest]
    in_reach = nearest_distance <= max_distance
    nearest_index[in_reach] = nearest[in_reach]
    return nearest_index


def channel_rows_at_times(data: xr.DataArray, times: np.ndarray) -> np.ndarray:
    """Take the rows of a (time, channel) variable at the given grid times.

    Args:
        data: Variable on "time" and one channel dimension (ts_channel, ida_point), carrying a "time" coordinate.
        times: Grid times [s], e.g. the TS slice times of map_ts_channels_to_rho_tor_norm.

    Returns:
        The (n_t, n_ch) rows at those times.
    """
    channel_dims = [dim for dim in data.dims if dim != "time"]
    values = data.transpose("time", *channel_dims).values
    return values[np.isin(data["time"].values, times)]


def channel_fit_rows(
    ds_shot: xr.Dataset, times: np.ndarray, prefix: str = "ts_channel"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the profile readings at the given times, converted to the fit units.

    The unprocessed files are SI (Te [eV], ne [m^-3]),
    the fits and every device's cleaning threshold are calibrated in Te [keV] and ne [1e20 m^-3].

    Args:
        ds_shot: One shot's unprocessed dataset, shot dim squeezed out.
        times: Grid times of the profile samples [s].
        prefix: Name prefix of the reading variables, f"{prefix}_t_e" and so on.
            The Thomson channels by default, DIII-D's IDA points are "ida".

    Returns:
        (te_y, te_err, ne_y, ne_err), each (n_t, n_ch) in the fit units.
    """
    rows = {
        name: np.asarray(
            channel_rows_at_times(ds_shot[f"{prefix}_{name}"], times), float
        )
        for name in ("t_e", "t_e_error", "n_e", "n_e_error")
    }
    return (
        rows["t_e"] * 1e-3,
        rows["t_e_error"] * 1e-3,
        rows["n_e"] * 1e-20,
        rows["n_e_error"] * 1e-20,
    )


def sigma_bp(cocos: int) -> float:
    """The COCOS sign of the poloidal field, sigma_Bp, which sets the sign of psi.

    Args:
        cocos: The COCOS index of a reconstruction, 1 to 18.

    Returns:
        +1.0 or -1.0.
    """
    return float(COCOS.with_index(int(cocos)).value.sign_Bp.value)


def cocos_from_signs(
    current, bcentr, simagx, sibdry, qpsi, logger_override=None
) -> int:
    """Identify the COCOS of a shot's reconstructions from the signs of their own data.

    The shot medians of Ip, B0, psi_boundary - psi_axis and q fix sigma_Bp and sigma_rho_theta_phi
    (eqdsk.cocos.identify_cocos), with phi counterclockwise from above and psi per radian.

    Args:
        current: (n_t,) plasma current [A].
        bcentr: (n_t,) vacuum toroidal field [T].
        simagx: (n_t,) poloidal flux at the magnetic axis [Wb/rad].
        sibdry: (n_t,) poloidal flux at the plasma boundary [Wb/rad].
        qpsi: (n_t, n_psi) safety factor.
        logger_override: Logger for the warning, the module logger when None.

    Returns:
        COCOS number (1, 3, 5, or 7).
        1 with a warning when a median is NaN or 0, which means no usable reconstruction.
    """
    if logger_override is None:
        logger_override = logger
    psi_rise = np.asarray(sibdry, dtype=float) - np.asarray(simagx, dtype=float)
    current_median = np.nanmedian(current)
    bcentr_median = np.nanmedian(bcentr)
    psi_rise_median = np.nanmedian(psi_rise)
    q_median = np.nanmedian(qpsi)
    medians = np.array([current_median, bcentr_median, psi_rise_median, q_median])
    if not np.all(np.isfinite(medians) & (medians != 0.0)):
        logger_override.warning(
            "No finite signs of Ip, B0, psi and q to identify the COCOS from. Assuming COCOS 1."
        )
        return 1
    # Only the sign of the boundary-to-axis rise matters, so the median rise stands in for the boundary
    cocos = identify_cocos(
        plasma_current=current_median,
        b_toroidal=bcentr_median,
        psi_at_boundary=psi_rise_median,
        psi_at_mag_axis=0.0,
        q_psi=np.array([q_median]),
        phi_clockwise_from_top=False,
        volt_seconds_per_radian=True,
    )
    return cocos.index


def orient_signal(geqdsk_data, efit_time):
    """Orient every retrieved signal time-first and transpose psirz to (T, r, z).

    No interpolation: each signal stays on its own reconstruction times.
    Mutates and returns the dict.

    Returns:
        The mutated geqdsk_data dict.
    """

    def _time_axis_first(data, n_time):
        """Move the axis whose length equals n_time to axis 0.

        Leaves 1D arrays and arrays already time-first unchanged.
        The MDS layouts differ per machine (some store profiles and the boundary as (spatial, T)),
        and a spatial axis of the same length as time would be mistaken for it.

        Returns:
            The array with time on axis 0.
        """
        if data.ndim < 2:
            return data
        if data.shape[0] == n_time:
            return data
        matches = [ax for ax, n in enumerate(data.shape) if n == n_time]
        if matches:
            return np.moveaxis(data, matches[0], 0)
        return data

    n_time = len(efit_time)
    for param, data in geqdsk_data.items():
        data = _time_axis_first(data, n_time)
        # psirz comes back (T, z, r) from MDS (dim_of order reversed against numpy).
        # The dataset labels dims (idx, r_grid, z_grid), so swap to (T, r, z).
        if param == "psirz" and data.ndim == 3:
            data = data.transpose(0, 2, 1)
        geqdsk_data[param] = data
    return geqdsk_data
