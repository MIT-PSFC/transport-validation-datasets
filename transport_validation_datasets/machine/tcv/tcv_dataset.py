"""TCV data workflow, built from the DEFUSE exports and the LIUQE reconstructions of the MEQ databases.

- DEFUSE, one MATLAB v7.3 export per shot: the measured 0D signals and the raw Thomson channels.
- MEQ databases: the LIUQE reconstructions, as the full GEQDSK block (sources.liuqe_geqdsk_dataset),
  whose flux map also places the Thomson channels in rho_tor_norm,
  the 0D signals of the reconstruction (LIUQE_SOURCES), and the measured plasma current LIUQE fits (LX.Ip).
DEFUSE's own spline fits of the profiles are not read, the channels are GP fit here like C-Mod's and MAST's.
Only the shots with both a DEFUSE export and a MEQ database are built.
TCV data has no release permission, so the datasets stop at the internal store (publishable False).
Both sources sit on the PSFC NFS (TCVSettings), so the unprocessed stage runs where that is mounted.
"""

from dataclasses import dataclass

import numpy as np
import xarray as xr
from loguru import logger
from numpy.lib.stride_tricks import sliding_window_view

from transport_validation_datasets.cleaning import (
    MAX_FIT_RHO_TOR_NORM,
    branch_disagreement_errors,
    drop_huge_error_readings,
    floor_errors,
    low_side_channels,
    persistently_low_channels,
)
from transport_validation_datasets.gp_fitting.batch_io import FitBounds, ShotFitInput
from transport_validation_datasets.machine.generic import (
    absent_heating_powers,
    channel_fit_rows,
    channel_rows_at_times,
    injected_power_on_grid,
    make_uniform_1kHz_timebase,
    map_ts_channels_to_rho_tor_norm,
    merge_standardized,
    normalized_beta,
    signal_on_grid,
    snap_signals_to_grid,
    snap_to_grid,
    ts_channel_dataset,
)
from transport_validation_datasets.machine.tcv.sources import (
    DefuseSignal,
    DefuseThomson,
    defuse_path,
    find_tcv_shots,
    liuqe_geqdsk_dataset,
    meqdb_path,
    read_defuse_signals,
    read_defuse_thomson,
    read_liuqe,
)
from transport_validation_datasets.store_schema import apply_signal_attrs
from transport_validation_datasets.workflow import DataWorkflow, DeviceSettings

# Standardized name -> measured DEFUSE signal, SI in DEFUSE, each placed causally (signal_on_grid).
# ip and b0 are LIUQE Ip and rBt / r0, copied from the GEQDSK block (DataWorkflow.add_equilibrium_signals).
# ip_measured is LX.Ip of the MEQ database (_zero_d_dataset), not DEFUSE I_P,
# which reads 15 to 21 kA low against LX.Ip on some shots between 60207 and 60433 and between 63179 and 63388.
ZERO_D_SOURCES = {
    "n_e_line_average": "NEavg",
    "power_radiated": "PradTot",
}
# LY field of the LIUQE reconstructions (read_liuqe) -> standardized name, the shape fields at the LCFS.
# They share the clock of the GEQDSK block, so they are snapped onto the 1 kHz timebase with it (_equilibrium_0d_dataset)
# and held from the last usable reconstruction (DataWorkflow.add_equilibrium_signals).
LIUQE_SOURCES = {
    "Wk": "energy_mhd",
    "Vp": "volume",
    "aminor": "minor_radius",
    "rgeom": "geometric_axis_r",
    "kappa": "elongation",
    "deltau": "triangularity_upper",
    "deltal": "triangularity_lower",
}
# Heating power -> DEFUSE signals summed into it, in MW.
# A system a shot does not have is absent from its export, or an empty placeholder, and counts as zero.
HEATING_SOURCES_MW = {
    "power_nbi": ("NBI", "NBI2"),
    "power_ec": ("ECRH",),
}

# PradTot follows the Thomson cadence (~17 ms) but often skips one or two samples (33-50 ms steps),
# or comes in bursts 50 ms apart (61056).
# The 1.5-step hold left gaps that cut ~10 percent of the kept time, and 60 ms bridges both.
# A causal zero-order hold, not smoothed_power, since PradTot already reads smooth.
PRAD_TOT_HOLD_FLOOR_S = 60e-3

# Every DEFUSE 0D signal a shot needs
REQUIRED_DEFUSE_SIGNALS = tuple(ZERO_D_SOURCES.values())
# Every DEFUSE 0D signal read from an export, the heating systems optional
DEFUSE_SIGNALS = (
    *REQUIRED_DEFUSE_SIGNALS,
    *(raw_name for raw_names in HEATING_SOURCES_MW.values() for raw_name in raw_names),
)

# Fringe jumps of the FIR interferometer, removed from the raw NEavg samples (remove_fringe_jumps).
# Smallest level shift read as a fringe jump [m^-3]. The clean jumps in 185 shots are 1.1-2.5e19.
FRINGE_JUMP_MIN_M3 = 1e19
# A fringe jump completes within a few raw samples, and no real density change is that fast.
# So a jump is looked for between the medians of this long on either side of each sample [s].
FRINGE_SHARP_WINDOW_S = 0.25e-3
# Fewest samples a fringe median window takes, so a slow record still has a median
FRINGE_MIN_WINDOW_SAMPLES = 3
# Sharp shifts closer together than this are one episode, such as a dropout and its recovery [s]
FRINGE_EPISODE_GAP_S = 5e-3
# The levels on either side of an episode are the medians from FRINGE_SETTLE_S to FRINGE_LEVEL_WINDOW_S away from it,
# so a spike decaying back to the level it left is not read as a jump [s]
FRINGE_SETTLE_S = 2e-3
FRINGE_LEVEL_WINDOW_S = 10e-3
# An episode longer than FRINGE_BURST_WINDOW_S, or this many corrected episodes within it,
# means the interferometer has lost count, and the rest of the record is cut
FRINGE_BURST_EPISODES = 3
FRINGE_BURST_WINDOW_S = 0.05
# An isolated upward jump must leave the corrected trace this long after its episode back level with the one before it [s],
# within FRINGE_PERSIST_TOLERANCE of the shift, else it was a real rise that decays (a pellet, 78656) and stays.
# A sharp drop is always a fringe jump, no density falls 1e19 within a millisecond.
# A jump with another corrected within the window's end is part of a fringe sequence and stands too:
# a slip and its recovery, a dropout (78927) or two fringes in a row, which a density ramp would make fail the check.
FRINGE_PERSIST_WINDOW_S = (0.02, 0.05)
FRINGE_PERSIST_TOLERANCE = 0.5

# Per-variable attributes. The store signals take their units and refs from STORE_SIGNAL_ATTRS.
SIGNAL_ATTRS = {
    "ip": {
        "description": "Plasma current from the LIUQE reconstruction (LY Ip), signed, held from the last usable reconstruction",
    },
    "b0": {
        "description": (
            "Vacuum toroidal field at r0 from the LIUQE reconstruction (LY rBt / r0), signed, "
            "held from the last usable reconstruction"
        ),
    },
    "r0": {"description": "Reference major radius b0 is given at, LIUQE's r0"},
    "energy_mhd": {
        "description": "Stored energy, 3/2 the volume integral of the pressure, from the LIUQE reconstruction (LY Wk)"
    },
    "beta_tor_norm": {
        "description": (
            "Normalized toroidal beta as IMAS defines it, 100 beta_tor a |b0| / |Ip|[MA] with beta_tor = 2 mu0 <p> / b0^2, "
            "<p> = 2 Wk / (3 Vp), a = aminor, b0 = rBt / r0, and Ip, all of the LIUQE reconstruction (LY), "
            "not DEFUSE BETAN, which normalizes with the volume-averaged vacuum field"
        ),
    },
    "volume": {
        "description": "Plasma volume inside the boundary, from the LIUQE reconstruction (LY Vp)"
    },
    "n_e_line_average": {
        "description": (
            "Line-averaged electron density from the FIR interferometer (DEFUSE NEavg), "
            "fringe jumps removed from the raw samples (non-causal), NaN from where the interferometer lost count"
        ),
    },
    "minor_radius": {
        "description": "Minor radius of the LCFS, (R_max - R_min) / 2, from the LIUQE reconstruction (LY aminor)",
    },
    "geometric_axis_r": {
        "description": "Major radius of the geometric center of the LCFS, (R_max + R_min) / 2, from the LIUQE reconstruction (LY rgeom)",
    },
    "elongation": {
        "description": "Elongation of the LCFS, from the LIUQE reconstruction (LY kappa)",
    },
    "triangularity_upper": {
        "description": "Upper triangularity of the LCFS, from the LIUQE reconstruction (LY deltau)",
    },
    "triangularity_lower": {
        "description": "Lower triangularity of the LCFS, from the LIUQE reconstruction (LY deltal)",
    },
    "power_radiated": {
        "description": (
            "Total radiated power including the divertor, bolometry (DEFUSE PradTot on its ~17 ms cadence, "
            "not smoothed further, held causally for at least 60 ms over skipped samples), clipped at 0"
        ),
    },
    "power_nbi": {
        "description": "Neutral beam power, summed over both beamlines (DEFUSE NBI + NBI2), zero where a beam is absent",
    },
    "power_ic": {"description": "Ion cyclotron heating power, zero (TCV has no ICRH)"},
    "power_lh": {
        "description": "Lower hybrid heating power, zero (TCV has no LHCD, DEFUSE P_LH is the L-H threshold power)",
    },
    "power_ec": {
        "description": "Electron cyclotron power, summed over gyrotrons (DEFUSE ECRH), zero where absent",
    },
    "ts_channel_r": {
        "description": "Major radius of the TS channel scattering volumes, the vertical laser chord (DEFUSE los/rchord)",
    },
    "ts_channel_z": {
        "description": "Height of the TS channel scattering volumes (DEFUSE los/zchord)",
    },
    "ts_channel_n_e": {
        "description": "Electron density measured by TS channels, calibrated to the FIR interferometer (DEFUSE Ne_rho raw)",
    },
    "ts_channel_n_e_error": {
        "description": "Electron density uncertainty of the TS channels (DEFUSE Ne_rho raw error_bar)",
    },
    "ts_channel_t_e": {
        "description": "Electron temperature measured by TS channels (DEFUSE Te_rho raw)",
    },
    "ts_channel_t_e_error": {
        "description": "Electron temperature uncertainty of the TS channels (DEFUSE Te_rho raw error_bar)",
    },
    "bcentr": {
        "description": (
            "Vacuum toroidal field at the GEQDSK reference radius rcentr, signed, LIUQE rBt / r0. "
            "The standardized b0 is this field held from the last usable reconstruction, and r0 is rcentr."
        ),
    },
}


@dataclass(frozen=True)
class TCVSources:
    """What one TCV shot is built from, in the layouts of the DEFUSE and MEQ readers.

    A workflow reading TCV from another source fills these and overrides TCVDataWorkflow.read_sources,
    so the grid placement, the GEQDSK block and the merge stay get_source_dataset's.

    Attributes:
        signals: The 0D signals by DEFUSE name (read_defuse_signals), SI, the heating powers in MW.
        thomson: The raw Thomson channels, ne calibrated to the FIR interferometer (read_defuse_thomson).
        liuqe: The LIUQE reconstructions, the fields read_liuqe returns.
    """

    signals: dict[str, DefuseSignal]
    thomson: DefuseThomson
    liuqe: dict[str, np.ndarray]


@dataclass(frozen=True)
class TCVSettings(DeviceSettings):
    """TCV settings, the [tcv] table of the config file.

    Attributes:
        defuse_dir: Directory of the DEFUSE exports, one TCVno{shot}.h5 per shot.
        meqdb_dir: Directory of the MEQ databases holding the LIUQE reconstructions, one TCV{shot}_meqdb.mat per shot.
    """

    defuse_dir: str = "/usr/local/mfe/ml_data_dump/TCV/DEFUSE/DEFUSE_DB/DB_mat/TCV"
    meqdb_dir: str = "/usr/local/mfe/ml_data_dump/TCV/meq_data/databases"


class TCVDataWorkflow(DataWorkflow):
    """TCV specific data workflow for creating and processing datasets."""

    settings_cls = TCVSettings
    signal_attrs = SIGNAL_ATTRS
    # No release permission for TCV data yet
    publishable = False
    # The vertical laser chord crosses the axis, the channels below it are one branch and those above the other
    fit_plot_branch_position = "ts_channel_z"
    fit_plot_branch_labels = ("TS below axis", "TS above axis")
    # The sources are files on disk, so only an OSError (a file system error) is retried, and any other is recorded
    transient_read_errors = (OSError,)

    min_pulse_length = 0.3
    min_filter = {
        "ip": 5e4,
        "energy_mhd": 1e3,
        # A broken FIR record reads ~0 or negative, and Thomson calibrated to it reads ~0 too (70353, 70356).
        # The lowest real plasma in 280 shots is 3.4e18 (74082, where Thomson agrees).
        "n_e_line_average": 2e18,
    }
    max_filter = {
        # Bad interferometer data can pass an absolute density cap at low ip
        "greenwald_fraction": 2.0,
    }
    # Only obvious spikes. In 246 shots only 75026 has a 5 ms P_rad peak above 3 MW (12 MW).
    transient_filter = {"power_ohm": (2e6, 0.0), "power_radiated": (5e6, 0.0)}
    energy_crash_filter = {"window": 0.01, "drop_over_peak": 0.65, "min_drop": 1e3}
    end_margin = 0.03
    failure_margin = 0.05
    # TCV bolometry reads a few percent of the input power or more, a dead bolometer far less
    min_radiated_fraction = 0.025
    # 5 of 246 shots radiate more than is put in, two by far (75026 4.1x with a 12 MW PradTot spike, 78926 1.7x),
    # while the 99th percentile is 1.17.
    max_radiated_fraction = 1.0
    # Thomson n_e is calibrated to the FIR, so this only catches a broken calibration of either
    density_ratio_bounds = (0.7, 1.3)
    # Ensure there is some minimum amount of profile data to fit per shot
    min_fresh_profiles = 10
    min_fresh_profile_rate = 20.0
    # 69972: the Te fit falls to ~0 eV on axis in 9 of its 14 fresh slices while Te at rho 0.5 is ~330 eV.
    # 79036: the LIUQE fit reads 5.6 percent under the measured current it fits (LX.Ip) at the median,
    # past 5 percent at every reconstruction,
    # and every signal of the reconstruction and the Thomson mapping come from that fit.
    shot_blacklist = (69972, 79036)

    # GP fit staging knobs, C-Mod's to start with, each slice normalized to a max of 1
    fit_min_points = 10
    # The TCV Thomson calibration is good to a few percent
    error_floors = {"te": (0.05, 0.01), "ne": (0.05, 0.01)}
    fit_bounds = {
        "te": FitBounds(l1_min=0.35, var_min=1.0),
        "ne": FitBounds(l1_min=0.55, l1_max=1.0, var_min=1.0),
    }

    def get_shotlist_from_source(self) -> list[int]:
        """List every shot with both a DEFUSE export and a LIUQE MEQ database.

        Returns:
            The shots, sorted.

        Raises:
            FileNotFoundError: If no shot has both.
        """
        shots = find_tcv_shots(self.settings.defuse_dir, self.settings.meqdb_dir)
        if not shots:
            raise FileNotFoundError(
                "No shot has both a DEFUSE export and a LIUQE MEQ database, see TCVSettings"
            )
        return shots

    def read_sources(self, shot: int) -> TCVSources | None:
        """Read one shot's DEFUSE export and MEQ database, what get_source_dataset builds the shot from.

        A workflow reading TCV from another source overrides this alone.

        Args:
            shot: Shot number to read.

        Returns:
            The sources, or None when the shot cannot be read, recorded with record_failed_shot.
        """
        defuse_file = defuse_path(self.settings.defuse_dir, shot)
        meqdb_file = meqdb_path(self.settings.meqdb_dir, shot)
        if not (defuse_file.exists() and meqdb_file.exists()):
            self.record_failed_shot(shot, "No DEFUSE export or no MEQ database.")
            return None
        signals = read_defuse_signals(defuse_file, DEFUSE_SIGNALS)
        thomson = read_defuse_thomson(defuse_file)
        if thomson is None:
            self.record_failed_shot(shot, "No raw Thomson Te and ne in DEFUSE.")
            return None
        liuqe = read_liuqe(meqdb_file)
        return TCVSources(signals=signals, thomson=thomson, liuqe=liuqe)

    def get_source_dataset(self, shot: int) -> xr.Dataset | None:
        """Read one shot's sources (read_sources) into standardized signals.

        The measured 0D signals are placed causally (signal_on_grid, _zero_d_dataset),
        while the LIUQE reconstructions, the 0D signals taken from them (_equilibrium_0d_dataset),
        and the Thomson slices are snapped to the nearest grid time without interpolation,
        since none is meaningful interpolated.
        LIUQE reconstructs every millisecond and Thomson fires every ~17 ms.
        The timebase runs to the last reconstruction whose |Ip| passes the ip min_filter.

        Args:
            shot: Shot number to read.

        Returns:
            The standardized dataset, or None when the shot cannot be built.
        """
        sources = self.read_sources(shot)
        if sources is None:
            return None
        signals = sources.signals
        missing = [name for name in REQUIRED_DEFUSE_SIGNALS if name not in signals]
        if missing:
            self.record_failed_shot(shot, f"Missing DEFUSE signals {missing}.")
            return None
        liuqe = sources.liuqe
        r0 = liuqe["r0"]
        ds_equilibrium_liuqe = liuqe_geqdsk_dataset(liuqe, shot)
        # The timebase ends at the last reconstruction whose current magnitude passes the ip filter
        current = ds_equilibrium_liuqe["current"].values
        ip_min = self.min_filter["ip"]
        with np.errstate(invalid="ignore"):
            mask_ip_valid = np.abs(current) >= ip_min
        if not mask_ip_valid.any():
            self.record_failed_shot(shot, f"|LIUQE Ip| never reaches {ip_min:.0f} A.")
            return None
        reconstruction_times = ds_equilibrium_liuqe["time"].values
        ip_end_time = float(reconstruction_times[mask_ip_valid].max())
        timebase = make_uniform_1kHz_timebase(ip_end_time)

        ds_thomson_native = _thomson_dataset(shot, sources.thomson, timebase)
        has_te = np.isfinite(ds_thomson_native["ts_channel_t_e"].values).any()
        has_ne = np.isfinite(ds_thomson_native["ts_channel_n_e"].values).any()
        if not (has_te and has_ne):
            self.record_failed_shot(
                shot, "No valid Thomson Te or no valid ne reading in the shot."
            )
            return None

        ds_equilibrium = snap_to_grid(ds_equilibrium_liuqe, timebase)
        ds_equilibrium_0d = _equilibrium_0d_dataset(
            shot, liuqe, ds_equilibrium, timebase
        )
        ds_thomson = snap_to_grid(ds_thomson_native, timebase)
        ds_0d = _zero_d_dataset(shot, signals, liuqe, timebase)

        datasets = [ds_0d, ds_equilibrium_0d, ds_equilibrium, ds_thomson]
        ds = merge_standardized(datasets, ds_equilibrium.attrs, r0)
        apply_signal_attrs(ds, SIGNAL_ATTRS)
        return ds

    def prepare_fit_input(self, shot: int, ds: xr.Dataset) -> ShotFitInput | None:
        """Build GP fit inputs for one shot from its unprocessed dataset.

        1: Map the TS channels onto rho_tor_norm through the nearest LIUQE reconstruction
        2: Convert to the fit units (Te [keV], ne [1e20 m^-3])
        3: Drop every channel whose Te or ne error exceeds its value (cleaning.drop_huge_error_readings)
        4: Drop, for the whole shot, the channels of each variable reading far under their neighbours (cleaning.persistently_low_channels)
        5: Floor the errors (error_floors, cleaning.floor_errors)
        6: Inflate the errors where the branches below and above the axis disagree (cleaning.branch_disagreement_errors)
        7: Drop the channels past cleaning.MAX_FIT_RHO_TOR_NORM

        The vertical chord at R = 0.9 m crosses every flux surface twice, below and above the axis.
        Te below the axis reads a few percent above Te above it (3-8 percent on four shots, ne 1-4 percent),
        so step 6 makes both branches consistent with a profile between them.
        Step 4 runs before it, so a broken channel does not inflate the errors of the good ones around it.
        The channels under the lower X-point are left unmapped by map_ts_channels_to_rho_tor_norm (private flux region).

        Args:
            shot: Shot number being staged.
            ds: The shot's unprocessed dataset.

        Returns:
            The fit input, or None when the shot has no Thomson slice to fit.
        """
        ds_shot = ds.squeeze("shot", drop=True)
        ts_times, rho_tor_norm = map_ts_channels_to_rho_tor_norm(
            ds_shot, self.settings.sol_extension
        )
        if ts_times.size == 0:
            logger.warning(f"Shot {shot}: no Thomson slices to fit")
            return None

        te_y, te_err, ne_y, ne_err = channel_fit_rows(ds_shot, ts_times)
        te_y, ne_y = drop_huge_error_readings(te_y, te_err, ne_y, ne_err, shot)

        te_low = persistently_low_channels(rho_tor_norm, te_y)
        ne_low = persistently_low_channels(rho_tor_norm, ne_y)
        te_y[:, te_low] = np.nan
        ne_y[:, ne_low] = np.nan
        if te_low.any() or ne_low.any():
            logger.info(
                f"Shot {shot}: dropped persistently low te channels {np.flatnonzero(te_low).tolist()} "
                f"and ne channels {np.flatnonzero(ne_low).tolist()}"
            )

        te_err = floor_errors(te_y, te_err, *self.error_floors["te"])
        ne_err = floor_errors(ne_y, ne_err, *self.error_floors["ne"])

        z_channel = channel_rows_at_times(ds_shot["ts_channel_z"], ts_times)
        below_axis = low_side_channels(rho_tor_norm, z_channel)
        te_err = branch_disagreement_errors(rho_tor_norm, te_y, te_err, below_axis)
        ne_err = branch_disagreement_errors(rho_tor_norm, ne_y, ne_err, below_axis)

        with np.errstate(invalid="ignore"):
            rho_tor_norm = np.where(
                rho_tor_norm <= MAX_FIT_RHO_TOR_NORM, rho_tor_norm, np.nan
            )

        return ShotFitInput(
            x=rho_tor_norm,
            te_y=te_y,
            te_err=te_err,
            ne_y=ne_y,
            ne_err=ne_err,
            time=ts_times,
        )


def _thomson_dataset(
    shot: int, thomson: DefuseThomson, timebase: np.ndarray
) -> xr.Dataset:
    """Collect the raw Thomson channels on their laser timebase (ts_channel_dataset).

    DEFUSE's exclusion flags are negative values or errors, which ts_channel_dataset drops with the NaN.

    Args:
        shot: Shot number being read.
        thomson: The shot's raw Thomson channels.
        timebase: Uniform 1 kHz timebase, used to drop slices outside the shot [s].

    Returns:
        Dataset on dims ("idx", "ts_channel") with "time"/"shot" coords.
    """
    readings_shape = thomson.te.shape
    r_rows = np.broadcast_to(thomson.r_channel, readings_shape)
    z_rows = np.broadcast_to(thomson.z_channel, readings_shape)
    return ts_channel_dataset(
        shot,
        thomson.time,
        r_rows,
        z_rows,
        te=thomson.te,
        te_error=thomson.te_error,
        ne=thomson.ne,
        ne_error=thomson.ne_error,
        timebase=timebase,
    )


def _equilibrium_0d_dataset(
    shot: int,
    liuqe: dict[str, np.ndarray],
    ds_equilibrium: xr.Dataset,
    timebase: np.ndarray,
) -> xr.Dataset:
    """Snap the 0D signals of the LIUQE reconstructions onto the grid times of their reconstructions.

    They share the clock of the GEQDSK block, so each is placed on the grid time its reconstruction is snapped to,
    NaN between, and DataWorkflow.add_equilibrium_signals holds them from the last usable reconstruction.
    beta_tor_norm is normalized as IMAS defines it (normalized_beta),
    from the stored energy, volume, minor radius, current, and vacuum field at r0 of the reconstruction.

    Args:
        shot: Shot number being read.
        liuqe: The reconstructions of the shot, from read_liuqe.
        ds_equilibrium: The GEQDSK block snapped onto the timebase, for the LIUQE current and vacuum field.
        timebase: Uniform 1 kHz timebase [s].

    Returns:
        Dataset of the LIUQE_SOURCES signals and beta_tor_norm on dim "idx", with "time" and "shot" coords.
    """
    signals_liuqe = {raw_name: liuqe[raw_name] for raw_name in LIUQE_SOURCES}
    snapped = snap_signals_to_grid(shot, liuqe["t"], signals_liuqe, timebase)
    data = {
        store_name: snapped[raw_name] for raw_name, store_name in LIUQE_SOURCES.items()
    }
    current = ds_equilibrium["current"].values
    bcentr = ds_equilibrium["bcentr"].values
    data["beta_tor_norm"] = normalized_beta(
        snapped["Wk"],
        snapped["Vp"],
        snapped["aminor"],
        bcentr,
        current,
    )
    return xr.Dataset(
        data_vars={name: ("idx", values) for name, values in data.items()},
        coords={
            "time": ("idx", timebase),
            "shot": ("idx", np.repeat(shot, timebase.size)),
        },
    )


def _zero_d_dataset(
    shot: int,
    signals: dict[str, DefuseSignal],
    liuqe: dict[str, np.ndarray],
    timebase: np.ndarray,
) -> xr.Dataset:
    """Place the measured 0D signals onto the timebase under standardized names.

    Every signal is placed causally (signal_on_grid), never interpolated, so no grid time draws on a later sample,
    PradTot held for at least PRAD_TOT_HOLD_FLOOR_S.
    The fringe jumps of NEavg are removed from its raw samples first (remove_fringe_jumps, non-causal).
    ip_measured is the measured plasma current LIUQE fits (LX.Ip), with its source sign.
    The 0D signals of the reconstruction are in _equilibrium_0d_dataset,
    and ip, b0, and power_ohm come from the LIUQE block (DataWorkflow.add_equilibrium_signals).

    Args:
        shot: Shot number being read.
        signals: The DEFUSE 0D signals, every REQUIRED_DEFUSE_SIGNALS among them.
        liuqe: The reconstructions of the shot, from read_liuqe, for LX_Ip on the clock t.
        timebase: Uniform 1 kHz timebase [s].

    Returns:
        Dataset of 0D signals on dim "idx", with "time" and "shot" coords.
    """
    density = signals[ZERO_D_SOURCES["n_e_line_average"]]
    density_corrected, cut_time = remove_fringe_jumps(density.time, density.values)
    if cut_time is not None:
        logger.info(
            f"Shot {shot}: the FIR interferometer lost count, NEavg cut from {cut_time:.3f} s"
        )
    signals_measured = {
        **signals,
        ZERO_D_SOURCES["n_e_line_average"]: DefuseSignal(
            time=density.time, values=density_corrected
        ),
    }
    hold_floors = {ZERO_D_SOURCES["power_radiated"]: PRAD_TOT_HOLD_FLOOR_S}
    ip_measured = signal_on_grid(liuqe["t"], liuqe["LX_Ip"], timebase)
    data = {"ip_measured": ip_measured}
    for store_name, raw_name in ZERO_D_SOURCES.items():
        signal = signals_measured[raw_name]
        hold_floor = hold_floors.get(raw_name, 0.0)
        data[store_name] = signal_on_grid(
            signal.time, signal.values, timebase, hold_floor
        )
    # Each record is 0 outside its span and NaN in its gaps (injected_power_on_grid), a system a shot lacks is 0.
    # A gap in one record leaves the others' sum, like the ECRH rows, a time in every record's gap stays NaN.
    for store_name, raw_names in HEATING_SOURCES_MW.items():
        records_on_grid = []
        for raw_name in raw_names:
            if raw_name in signals:
                record = signals[raw_name]
                record_on_grid = injected_power_on_grid(
                    record.time, record.values, timebase
                )
                records_on_grid.append(record_on_grid)
        if not records_on_grid:
            data[store_name] = np.zeros(timebase.size)
            continue
        records_stacked = np.stack(records_on_grid)
        mask_any_finite = np.isfinite(records_stacked).any(axis=0)
        power_summed_MW = np.nansum(records_stacked, axis=0)
        power_MW = np.where(mask_any_finite, power_summed_MW, np.nan)
        data[store_name] = power_MW * 1e6
    # TCV has no ICRF or lower hybrid
    powers_absent = absent_heating_powers(timebase, ("power_ic", "power_lh"))
    data.update(powers_absent)

    return xr.Dataset(
        data_vars={name: ("idx", values) for name, values in data.items()},
        coords={
            "time": ("idx", timebase),
            "shot": ("idx", np.repeat(shot, timebase.size)),
        },
    )


def _sharp_shift_samples(density: np.ndarray, n_sharp: int) -> np.ndarray:
    """Find the samples across which the density shifts sharply.

    A sample counts when the median of the next n_sharp samples differs from the median of the n_sharp up to it
    by FRINGE_JUMP_MIN_M3 or more.

    Args:
        density: (n,) NEavg samples [m^-3].
        n_sharp: Samples in each median window.

    Returns:
        The samples, in order.
    """
    sample_windows = sliding_window_view(density, n_sharp)
    window_medians = np.median(sample_windows, axis=1)
    # Shift across the boundary after sample k, for k from n_sharp - 1 to n - n_sharp - 1
    sharp_shift = window_medians[n_sharp:] - window_medians[:-n_sharp]
    sharp_shift_magnitude = np.abs(sharp_shift)
    idx_window_pair = np.flatnonzero(sharp_shift_magnitude >= FRINGE_JUMP_MIN_M3)
    return idx_window_pair + n_sharp - 1


def _fringe_episode_spans(
    sample_time: np.ndarray, idx_sharp: np.ndarray, n_sharp: int
) -> tuple[np.ndarray, np.ndarray]:
    """First and last sample of each episode: sharp shifts within FRINGE_EPISODE_GAP_S, with their sharp windows.

    Args:
        sample_time: (n,) sample times [s].
        idx_sharp: The sharp shifts (_sharp_shift_samples).
        n_sharp: Samples in each median window.

    Returns:
        (span_first, span_last): the first and last sample of every episode.
    """
    sharp_times = sample_time[idx_sharp]
    sharp_gaps = np.diff(sharp_times)
    mask_episode_start = np.r_[True, sharp_gaps > FRINGE_EPISODE_GAP_S]
    episode_start = np.flatnonzero(mask_episode_start)
    episode_stop = np.r_[episode_start[1:], idx_sharp.size]
    idx_first_shift = idx_sharp[episode_start]
    idx_last_shift = idx_sharp[episode_stop - 1]
    span_first = np.maximum(idx_first_shift - n_sharp + 1, 0)
    span_last = np.minimum(idx_last_shift + n_sharp, sample_time.size - 1)
    return span_first, span_last


def _level_samples(
    idx_settled: np.ndarray, idx_adjacent: np.ndarray, n_sharp: int
) -> np.ndarray:
    """The settled samples on one side of an episode, or the ones next to it when a neighbor leaves too few.

    Args:
        idx_settled: The settled samples on that side.
        idx_adjacent: The samples next to the episode on that side.
        n_sharp: Fewest settled samples to take.

    Returns:
        The samples the side's level is the median of.
    """
    if idx_settled.size >= n_sharp:
        return idx_settled
    return idx_adjacent


@dataclass
class _FringeCorrection:
    """One episode remove_fringe_jumps corrected, kept to judge and undo the correction."""

    first: int
    last: int
    level_before: float
    shift: float
    idx_adjacent_before: np.ndarray
    idx_adjacent_after: np.ndarray


def _line_across_episode(
    sample_time: np.ndarray,
    density: np.ndarray,
    first: int,
    last: int,
    idx_adjacent_before: np.ndarray,
    idx_adjacent_after: np.ndarray,
):
    """Replace an episode's samples, in place, by a straight line between the medians of the samples next to it.

    Args:
        sample_time: (n,) sample times [s].
        density: (n,) NEavg [m^-3], modified in place.
        first: First sample of the episode.
        last: Last sample of the episode.
        idx_adjacent_before: The samples next to it before.
        idx_adjacent_after: The samples next to it after.
    """
    edge_before = np.nanmedian(density[idx_adjacent_before])
    edge_after = np.nanmedian(density[idx_adjacent_after])
    edge_times = [sample_time[first - 1], sample_time[last + 1]]
    span_times = sample_time[first : last + 1]
    density[first : last + 1] = np.interp(
        span_times, edge_times, [edge_before, edge_after]
    )


def _correction_persists(
    sample_time: np.ndarray,
    density_corrected: np.ndarray,
    correction: _FringeCorrection,
) -> bool:
    """Whether the corrected trace FRINGE_PERSIST_WINDOW_S after an episode is back level with the one before it.

    Args:
        sample_time: (n,) sample times [s].
        density_corrected: (n,) NEavg with every correction made so far [m^-3].
        correction: The episode's correction.

    Returns:
        True within FRINGE_PERSIST_TOLERANCE of the shift, and when no finite sample lies in the window.
    """
    time_last = sample_time[correction.last]
    window_start = time_last + FRINGE_PERSIST_WINDOW_S[0]
    window_end = time_last + FRINGE_PERSIST_WINDOW_S[1]
    mask_window = (sample_time > window_start) & (sample_time <= window_end)
    density_window = density_corrected[mask_window]
    if not np.isfinite(density_window).any():
        return True
    level_late = np.nanmedian(density_window)
    level_offset = abs(level_late - correction.level_before)
    return level_offset <= FRINGE_PERSIST_TOLERANCE * abs(correction.shift)


def remove_fringe_jumps(
    sample_time: np.ndarray, density: np.ndarray
) -> tuple[np.ndarray, float | None]:
    """The raw NEavg samples with the interferometer fringe jumps removed, non-causally.

    A sharp shift is a sample after which the median of the next FRINGE_SHARP_WINDOW_S
    differs from the median of the FRINGE_SHARP_WINDOW_S up to it by FRINGE_JUMP_MIN_M3 or more.
    Sharp shifts within FRINGE_EPISODE_GAP_S of each other form one episode.
    When the settled levels on either side of an episode differ by FRINGE_JUMP_MIN_M3 or more,
    the difference is removed from everything after it.
    The samples inside every episode are replaced by a straight line between its edges.
    So a spike that decays back, or a dropout that recovers, only loses its inside.
    An episode longer than FRINGE_BURST_WINDOW_S, or FRINGE_BURST_EPISODES corrections within it,
    means the interferometer has lost count, and every sample from the start of the first such episode on is NaN.
    Before that, an isolated upward correction that leaves the trace off level FRINGE_PERSIST_WINDOW_S later is undone
    (_correction_persists), the last first, so no undo moves the levels of one still to be judged.

    Args:
        sample_time: (n,) sorted, unique sample times [s].
        density: (n,) NEavg [m^-3].

    Returns:
        (n,) the corrected samples, and the time the record is cut from, None when it is not.
    """
    density_corrected = density.copy()
    # No sample step to size the windows with
    if density.size < 2:
        return density_corrected, None
    sample_steps = np.diff(sample_time)
    sample_step = float(np.median(sample_steps))
    n_sharp_window = round(FRINGE_SHARP_WINDOW_S / sample_step)
    n_sharp = max(FRINGE_MIN_WINDOW_SAMPLES, n_sharp_window)
    if density.size < 2 * n_sharp + 1:
        return density_corrected, None
    idx_sharp = _sharp_shift_samples(density, n_sharp)
    if idx_sharp.size == 0:
        return density_corrected, None
    span_first, span_last = _fringe_episode_spans(sample_time, idx_sharp, n_sharp)

    idx_samples = np.arange(density.size)
    corrections = []
    lost_count_time = np.inf
    for i_episode in range(span_first.size):
        first = span_first[i_episode]
        last = span_last[i_episode]
        # The levels stop short of the neighboring episodes
        previous_last = span_last[i_episode - 1] if i_episode > 0 else -1
        next_first = (
            span_first[i_episode + 1]
            if i_episode + 1 < span_first.size
            else density.size
        )
        time_first = sample_time[first]
        time_last = sample_time[last]
        if time_last - time_first > FRINGE_BURST_WINDOW_S:
            lost_count_time = time_first
            break
        mask_before = (sample_time >= time_first - FRINGE_LEVEL_WINDOW_S) & (
            sample_time < time_first - FRINGE_SETTLE_S
        )
        mask_after = (sample_time > time_last + FRINGE_SETTLE_S) & (
            sample_time <= time_last + FRINGE_LEVEL_WINDOW_S
        )
        mask_before &= idx_samples > previous_last
        mask_after &= idx_samples < next_first
        adjacent_before_first = max(previous_last + 1, first - n_sharp)
        adjacent_after_stop = min(next_first, last + 1 + n_sharp)
        idx_adjacent_before = np.arange(adjacent_before_first, first)
        idx_adjacent_after = np.arange(last + 1, adjacent_after_stop)
        if idx_adjacent_before.size == 0 or idx_adjacent_after.size == 0:
            continue
        idx_settled_before = np.flatnonzero(mask_before)
        idx_settled_after = np.flatnonzero(mask_after)
        idx_before = _level_samples(idx_settled_before, idx_adjacent_before, n_sharp)
        idx_after = _level_samples(idx_settled_after, idx_adjacent_after, n_sharp)
        level_before = np.nanmedian(density_corrected[idx_before])
        level_after = np.nanmedian(density_corrected[idx_after])
        level_shift = level_after - level_before
        if np.abs(level_shift) >= FRINGE_JUMP_MIN_M3:
            density_corrected[last + 1 :] -= level_shift
            correction = _FringeCorrection(
                first,
                last,
                level_before,
                level_shift,
                idx_adjacent_before,
                idx_adjacent_after,
            )
            corrections.append(correction)
        _line_across_episode(
            sample_time,
            density_corrected,
            first,
            last,
            idx_adjacent_before,
            idx_adjacent_after,
        )

    # Judged on every correction, since inside a burst the trace never settles for the persistence check
    episode_times = np.array(
        [sample_time[correction.first] for correction in corrections]
    )
    for episode_time in episode_times:
        mask_burst = (episode_times >= episode_time) & (
            episode_times <= episode_time + FRINGE_BURST_WINDOW_S
        )
        if mask_burst.sum() >= FRINGE_BURST_EPISODES:
            lost_count_time = min(lost_count_time, episode_time)
            break
    density_corrected[sample_time >= lost_count_time] = np.nan

    # Last first: undoing a correction shifts only what follows it, so the level before each one stays as measured
    for correction in reversed(corrections):
        correction_time = sample_time[correction.first]
        if correction_time >= lost_count_time or correction.shift < 0:
            continue
        time_to_others = np.abs(episode_times - correction_time)
        n_neighbours = int((time_to_others <= FRINGE_PERSIST_WINDOW_S[1]).sum()) - 1
        if n_neighbours > 0:
            continue
        if _correction_persists(sample_time, density_corrected, correction):
            continue
        density_corrected[correction.last + 1 :] += correction.shift
        _line_across_episode(
            sample_time,
            density_corrected,
            correction.first,
            correction.last,
            correction.idx_adjacent_before,
            correction.idx_adjacent_after,
        )
    if not np.isfinite(lost_count_time):
        return density_corrected, None
    return density_corrected, float(lost_count_time)
