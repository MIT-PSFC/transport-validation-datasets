"""DIII-D data workflow, built from MDSplus through disruption-py and the IDA profile databases.

- MDSplus, two disruption-py retrievals per shot (dispy_methods.py):
  the 0D signals, and the full GEQDSK block of the shot's DISPY EFIT, the 1 kHz disruption-efit.
- IDA (integrated data analysis), one file per shot in a priority list of databases (ida.py):
  the Te and ne profiles, already GP fit on IDA's psi_N points.
  The ida fit method carries them onto rho_tor_norm through the DISPY q profile, nothing is refit.
TCV and DIII-D data has no release permission, so the datasets stop at the internal store (publishable False).
The sources sit on the DIII-D servers and /fusion/projects, so the unprocessed stage runs on omega.
OMEGA's system MDSplus cannot import under numpy 2, where disruption-py falls back to the mdsthin thin client by itself.
"""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import xarray as xr
from disruption_py.machine.tokamak import Tokamak
from disruption_py.settings import RetrievalSettings
from disruption_py.workflow import get_database
from loguru import logger

from transport_validation_datasets.dispy_utils import (
    retrieval_failure_reason,
    retrieve_shot,
)
from transport_validation_datasets.gp_fitting.batch_io import ShotFitInput
from transport_validation_datasets.machine.d3d.dispy_methods import (
    R0,
    D3DMethods,
    Uniform1kHzTimeSetting,
    dispy_efit_tree,
)
from transport_validation_datasets.machine.d3d.ida import (
    IdaDatabase,
    find_ida_path,
    find_ida_shots,
    ida_databases,
    ida_dataset,
)
from transport_validation_datasets.machine.generic import (
    absent_heating_powers,
    channel_fit_rows,
    channel_rows_at_times,
    nearest_usable_reconstructions,
    profile_sample_mask,
    rho_tor_norm_rows,
    snap_to_grid,
)
from transport_validation_datasets.store_schema import apply_signal_attrs
from transport_validation_datasets.workflow import DataWorkflow, DeviceSettings

# The 0D retrieval, custom methods only (dispy_methods.D3DMethods).
# The measured signals are placed on the timebase causally, the EFIT scalars snapped onto it.
ZERO_D_RUN_METHODS = [
    "get_plasma_current",  # ip_measured
    "get_efit_scalars",  # wmhd, volume, beta_tor_norm
    "get_line_average_density",  # n_e_line_average
    "get_radiated_power",  # p_rad
    "get_heating_powers",  # p_nbi, p_ech, p_helicon
    "get_boundary_parameters",  # aminor, rsurf, kappa, tritop, tribot
]
# Standardized name -> disruption-py column, SI. ip_measured keeps its source sign.
# ip and b0 are the EFIT cpasma and bcentr, copied from the GEQDSK block (DataWorkflow.add_equilibrium_signals).
ZERO_D_SOURCES = {
    "ip_measured": "ip_measured",
    "energy_mhd": "wmhd",
    "beta_tor_norm": "beta_tor_norm",
    "volume": "volume",
    "n_e_line_average": "n_e_line_average",
    "minor_radius": "aminor",
    "geometric_axis_r": "rsurf",
    "elongation": "kappa",
    "triangularity_upper": "tritop",
    "triangularity_lower": "tribot",
    "power_radiated": "p_rad",
    "power_nbi": "p_nbi",
    "power_ec": "p_ech",
    # The schema has no helicon channel and DIII-D has no lower hybrid
    "power_lh": "p_helicon",
}

# The IDA databases, searched in priority order: a shot is read from the first database that has a file for it,
# and patterns may hold * wildcards. A database with a shotlist (a file in machine/d3d) only serves the shots on it.
# The union across databases is the default shotlist.
# The first two are full IDA, the rest IDA-lite (fewer diagnostics), and the results are very similar:
# the TMDB_V1c fits match HBP_database to a few percent on their 38 shared shots.
# The general-purpose databases hold thousands of shots each and are taken for HBP shots only.
DEFAULT_IDA_DATABASES = [
    {"pattern": "/fusion/projects/results/ida-results/HBP_database/IDA_{shot}_.cdf"},
    {
        "pattern": "/fusion/projects/xpsi/nelsonand/VVUQ/Output_KumarJul9/IDA_{shot}_*_.cdf"
    },
    {
        "pattern": "/fusion/projects/results/ida-results/TMDB_V1c/Output/IDA_{shot}_.cdf",
        "shotlist": "HBP_shotlist_2013_2025",
    },
    {
        "pattern": "/fusion/projects/results/ida-results/TMDB_V1a/Output/IDA_{shot}_.cdf",
        "shotlist": "HBP_shotlist_2013_2025",
    },
    {
        "pattern": "/fusion/projects/results/ida-results/TokaMaker_database/IDA_{shot}_.cdf",
        "shotlist": "HBP_shotlist_2013_2025",
    },
]

# Per-variable attributes. The store signals take their units and refs from STORE_SIGNAL_ATTRS.
SIGNAL_ATTRS = {
    "ip": {
        "description": (
            "Plasma current from the 1 kHz DISPY EFIT (g-eqdsk cpasma), signed, "
            "held from the last usable reconstruction"
        ),
    },
    "b0": {
        "description": (
            "Vacuum toroidal field at r0 from the 1 kHz DISPY EFIT (g-eqdsk bcentr), signed, "
            "held from the last usable reconstruction"
        ),
    },
    "r0": {
        "description": "Reference major radius b0 is given at, the fixed 1.6955 m where EFIT quotes bcentr (rcentr)"
    },
    "ida_file": {"description": "IDA file the profiles of the shot are read from"},
    "energy_mhd": {"description": "Stored energy from the 1 kHz DISPY EFIT (wmhd)"},
    "beta_tor_norm": {
        "description": (
            "Normalized toroidal beta as IMAS defines it, 100 beta_tor aminor |bcentr| / |ipmhd|[MA] with beta_tor = 2 mu0 <p> / bcentr^2, "
            "<p> = 2 wmhd / (3 volume) of the 1 kHz DISPY EFIT and bcentr the vacuum field at rcentr = r0, "
            "not the tree betan, which normalizes with the vacuum field at rout"
        ),
    },
    "volume": {
        "description": "Plasma volume inside the boundary, 1 kHz DISPY EFIT volume"
    },
    "n_e_line_average": {
        "description": "Line-averaged electron density from the DISPY EFIT tree (density), else the PCS estimate (PTDATA dssdenest)",
    },
    "minor_radius": {
        "description": "Minor radius of the plasma boundary, DISPY EFIT aminor"
    },
    "geometric_axis_r": {
        "description": "Major radius of the geometric center of the boundary, DISPY EFIT rsurf",
    },
    "elongation": {
        "description": "Elongation of the plasma boundary, DISPY EFIT kappa"
    },
    "triangularity_upper": {
        "description": "Upper triangularity of the plasma boundary, DISPY EFIT tritop",
    },
    "triangularity_lower": {
        "description": "Lower triangularity of the plasma boundary, DISPY EFIT tribot",
    },
    "power_radiated": {
        "description": (
            "Total radiated power including the divertor, bolometer analysis prad_tot (4 ms), "
            "smoothed by a centered 50 ms boxcar applied twice to the raw channels (non-causal), clipped at 0"
        ),
    },
    "power_nbi": {
        "description": "Neutral beam power injected into the vessel (pinj), zero outside its record and on shots without beams"
    },
    "power_ic": {
        "description": "Ion cyclotron heating power, zero (the ICRF system holds no power record in these campaigns)",
    },
    "power_lh": {
        "description": (
            "Helicon (476 MHz fast wave) net launched power, forward minus reflected over both couplers (rf twapwr), "
            "stored here since the schema has no helicon channel and DIII-D has no lower hybrid. "
            "Zero outside its record and on shots without the helicon"
        ),
    },
    "power_ec": {
        "description": "Electron cyclotron power injected into the vessel (echpwrc), zero outside its record and on shots without ECH"
    },
    "ida_psi_n": {
        "description": "Normalized poloidal flux of the IDA profile points, from the reconstruction IDA uses",
        "units": "1",
    },
    "ida_t_e": {
        "description": "IDA electron temperature fit on its psi_n points",
        "units": "eV",
    },
    "ida_t_e_error": {
        "description": "1-sigma uncertainty of the IDA electron temperature fit",
        "units": "eV",
    },
    "ida_n_e": {
        "description": "IDA electron density fit on its psi_n points",
        "units": "m^-3",
    },
    "ida_n_e_error": {
        "description": "1-sigma uncertainty of the IDA electron density fit",
        "units": "m^-3",
    },
}


@dataclass(frozen=True)
class D3DSettings(DeviceSettings):
    """DIII-D settings, the [d3d] table of the config file.

    Attributes:
        runtag: code_rundb runtag of the EFIT runs every EFIT signal comes from, the 1 kHz disruption-efit.
            A shot without a run under it is skipped.
        ida_databases: The IDA databases in priority order, one {"pattern", "shotlist"} table each,
            shotlist optional (see DEFAULT_IDA_DATABASES).
        max_ida_lookahead: Longest time an IDA fit window may reach past its slice time [s],
            a slice reaching further is dropped at the read (ida_dataset).
            The slices keep their window-center times, so a stored IDA profile uses data up to this long after its time.
        max_ida_core_te: Highest Te an IDA slice may hold at its innermost psi_N point [eV],
            a hotter slice is dropped at the read (ida_dataset).
            The IDA slices with small core errors stay under about 16 keV,
            while nearly every slice above 20 keV has a core error of +-10 keV, likely broken.
    """

    runtag: str = "DISPY"
    ida_databases: list = field(default_factory=lambda: list(DEFAULT_IDA_DATABASES))
    max_ida_lookahead: float = 0.030
    max_ida_core_te: float = 20e3


class D3DDataWorkflow(DataWorkflow):
    """DIII-D specific data workflow for creating and processing datasets."""

    settings_cls = D3DSettings
    signal_attrs = SIGNAL_ATTRS
    # IDA folders differ in their IDA-lite settings, so the store names the file of every shot
    per_shot_attrs = ("ida_file",)
    # The profiles are the GP fits IDA makes, carried onto the fit grid rather than refit
    fit_methods = ("ida",)
    prefit_profiles = True
    # No release permission for DIII-D data yet
    publishable = False
    # A lost link to the SQL or MDSplus servers (dispy_efit_tree, _retrieval_failure) or to /fusion,
    # every other error is recorded with the shot
    transient_read_errors = (OSError,)

    min_pulse_length = 0.5
    min_filter = {
        "ip": 2e5,
        "energy_mhd": 1e4,
        # Ramp-ups reach 1e18 (199121), interferometer dropouts read below 3e17 (203836, 204188),
        # and a lost fringe count drives it negative (199126, down to -1.7e20)
        "n_e_line_average": 5e17,
    }
    max_filter = {
        "greenwald_fraction": 2.0,
        # DIII-D ECRF gyrotrons cannot exceed this, catches corrupted echpwrc traces such as 198890
        "power_ec": 6e6,
    }
    # Only obvious spikes, these signals tend to be noisy on DIII-D
    transient_filter = {"power_ohm": (10e6, 0.0), "power_radiated": (15e6, 0.0)}
    # Fitted to 53 hand-labeled crashes:
    # every real event falls by at least 0.5 of the peak within 50 ms (impurity injections, reconnection events, one EFIT spike),
    # often stepping down over 30-50 ms, while the largest normal sawtooth crash (203540) falls 0.47.
    # The smallest labeled crash loses 0.26 MJ, so the 100 kJ floor only keeps low-energy shots' noise out.
    energy_crash_filter = {"window": 0.05, "drop_over_peak": 0.5, "min_drop": 1e5}
    # The plasma ends at the last grid time with ip above its threshold.
    # The thermal quench of a disruption can come ~60 ms before that end (199122).
    end_margin = 0.1
    failure_margin = 0.1
    min_radiated_fraction = 0.025
    # More radiated than put in, the same physical ceiling as the other devices (not checked on DIII-D data)
    max_radiated_fraction = 1.0
    density_ratio_bounds = (0.7, 1.3)
    # IDA profiles are slow, so there is no rate floor,
    # but we still want to ensure there's some minimum amount of profile data to fit per shot
    min_fresh_profiles = 10
    # 203549, 203551, 203554: failed shots of run 20250529 (density limit with HFS pellets).
    # The beams did not fire ("No beams" in the logbook), so they are ohmic, pellet-perturbed, and 203554 disrupts.
    shot_blacklist = (203549, 203551, 203554)

    @cached_property
    def ida_databases(self) -> list[IdaDatabase]:
        """Build the IDA databases of the settings, in priority order.

        Returns:
            The databases.
        """
        return ida_databases(self.settings.ida_databases)

    def get_shotlist_from_source(self) -> list[int]:
        """List the union of the shots every IDA database serves.

        Returns:
            The shots, sorted.

        Raises:
            FileNotFoundError: If no database has a file.
        """
        shots = find_ida_shots(self.ida_databases)
        if not shots:
            raise FileNotFoundError("No IDA files found in any configured IDA database")
        return shots

    def get_source_dataset(self, shot: int) -> xr.Dataset | None:
        """Read one shot from MDSplus and its IDA file into standardized signals.

        The measured 0D signals are placed causally (signal_on_grid),
        while the EFIT scalars, the GEQDSK block and the IDA slices are snapped to the nearest grid time
        without interpolation.
        The IDA file is read first, so a file that cannot be read or keeps no slice fails the shot
        before any data server read, and is recorded, not retried.
        The DISPY EFIT tree of the shot is found once (dispy_efit_tree), and both retrievals read it.
        A hook that raised in either retrieval fails the shot with its error,
        since disruption-py would only leave NaN columns or no data,
        and a lost data server raises OSError (_retrieval_failure), so the next run retries the shot.

        Args:
            shot: Shot number to read.

        Returns:
            The standardized dataset, or None when the shot cannot be built.
        """
        ida_path = find_ida_path(shot, self.ida_databases)
        if ida_path is None:
            # No failure note, so a database filled in later is searched on the next run
            logger.warning(f"Shot {shot}: no IDA file in any database, skipped")
            return None
        try:
            ds_ida_native = ida_dataset(
                ida_path,
                shot,
                self.settings.max_ida_lookahead,
                self.settings.max_ida_core_te,
            )
        except (OSError, KeyError, ValueError) as error:
            # xarray raises ValueError when no backend can open the file
            self.record_failed_shot(shot, f"IDA file {ida_path} unreadable: {error!r}")
            return None
        if ds_ida_native.sizes["idx"] == 0:
            max_lookahead_ms = self.settings.max_ida_lookahead * 1e3
            max_core_te_keV = self.settings.max_ida_core_te / 1e3
            self.record_failed_shot(
                shot,
                f"No IDA slice left after dropping those whose fit window ends over {max_lookahead_ms:g} ms after the slice time "
                f"or whose core Te is over {max_core_te_keV:g} keV.",
            )
            return None
        database = get_database(Tokamak.D3D)
        efit_tree = dispy_efit_tree(database, shot, self.settings.runtag)
        ds_0d = _retrieve(shot, efit_tree, ZERO_D_RUN_METHODS, [D3DMethods])
        failure_reason = _retrieval_failure(shot, ds_0d, "0D data")
        if failure_reason is not None:
            self.record_failed_shot(shot, failure_reason)
            return None
        ds_equilibrium = _retrieve(
            shot,
            efit_tree,
            ["get_geqdsk_parameters"],
            [D3DMethods.get_geqdsk_parameters],
        )
        failure_reason = _retrieval_failure(shot, ds_equilibrium, "GEQDSK block")
        if failure_reason is not None:
            self.record_failed_shot(shot, failure_reason)
            return None

        timebase = ds_0d["time"].values
        ds_ida_snapped = snap_to_grid(ds_ida_native, timebase)
        ds_ida = ds_ida_snapped.set_index(idx=["shot", "time"]).unstack("idx")
        if not ds_ida["ida_t_e"].notnull().any():
            self.record_failed_shot(shot, "No IDA slice inside the EFIT time range.")
            return None

        ds = xr.merge(
            [ds_0d, ds_equilibrium, ds_ida], compat="no_conflicts", join="outer"
        )
        rename = {
            source: name for name, source in ZERO_D_SOURCES.items() if source != name
        }
        ds = ds.rename(rename)
        # The ICRF system of DIII-D holds no power record in these campaigns
        powers_absent = absent_heating_powers(ds["ip_measured"], ("power_ic",))
        ds = ds.assign(powers_absent)
        # Added to disruption-py's source stamp, not in place of it
        ds.attrs.update(
            {
                "cocos": ds_equilibrium.attrs["cocos"],
                # Per shot like cocos, the stack stage stores it as the r0 variable
                "r0": R0,
                "efit_runtag": self.settings.runtag,
                "efit_tree": efit_tree,
                "ida_file": str(ida_path),
            }
        )
        apply_signal_attrs(ds, SIGNAL_ATTRS)
        return ds

    def prefit_dropped_samples(self, ds_shot: xr.Dataset) -> np.ndarray:
        """Mark the grid times with an IDA reading that prepare_fit_input stages no slice for.

        Those are the times with ne but no Te (_ida_slice_mask) and the slices _screened_ida_rows drops whole.

        Args:
            ds_shot: One shot's dataset, shot dim squeezed out.

        Returns:
            (n_t,) True at the dropped samples.
        """
        has_slice = _ida_slice_mask(ds_shot)
        slice_times = ds_shot["time"].values[has_slice]
        *_, mask_slice_dropped = _screened_ida_rows(ds_shot, slice_times)
        mask_staged = np.zeros(has_slice.size, dtype=bool)
        index_slices = np.flatnonzero(has_slice)
        index_staged = index_slices[~mask_slice_dropped]
        mask_staged[index_staged] = True
        mask_reading = profile_sample_mask(ds_shot)
        return mask_reading & ~mask_staged

    def prepare_fit_input(self, shot: int, ds: xr.Dataset) -> ShotFitInput | None:
        """Map one shot's IDA slices onto rho_tor_norm for the ida fit method.

        1: Convert to the fit units (Te [keV], ne [1e20 m^-3]),
           and drop the points and slices no fit may use (_screened_ida_rows)
        2: Map each slice's psi_N points onto rho_tor_norm through the q profile of the nearest usable reconstruction

        IDA's psi_N comes from the reconstruction IDA uses, which the files do not name, while q comes from the DISPY EFIT.

        Args:
            shot: Shot number being staged.
            ds: The shot's unprocessed dataset.

        Returns:
            The fit input, or None when the shot has no IDA slice.
        """
        ds_shot = ds.squeeze("shot", drop=True)
        has_slice = _ida_slice_mask(ds_shot)
        slice_times = ds_shot["time"].values[has_slice]
        if slice_times.size == 0:
            logger.warning(f"Shot {shot}: no IDA slices to carry over")
            return None

        psi_n_rows, te_y, te_err, ne_y, ne_err, mask_slice_dropped = _screened_ida_rows(
            ds_shot, slice_times
        )
        n_dropped = np.count_nonzero(mask_slice_dropped)
        if n_dropped:
            logger.info(
                f"Shot {shot}: dropped {n_dropped} IDA slices without a usable Te or ne point"
            )

        eq_index = nearest_usable_reconstructions(ds_shot, slice_times)
        qpsi = ds_shot["qpsi"].transpose("time", "psi_idx").values
        rho_tor_norm = rho_tor_norm_rows(
            psi_n_rows, eq_index, qpsi, self.settings.sol_extension
        )
        n_unmapped = int((eq_index < 0).sum())
        if n_unmapped:
            logger.debug(
                f"Shot {shot}: no usable equilibrium at {n_unmapped} of {eq_index.size} IDA slices"
            )

        return ShotFitInput(
            x=rho_tor_norm,
            te_y=te_y,
            te_err=te_err,
            ne_y=ne_y,
            ne_err=ne_err,
            time=slice_times,
        )

    def fit_plot_channel_groups(
        self, shot: int, fit_input: ShotFitInput
    ) -> list | None:
        """Label the plotted points as the IDA fit points, on the psi_N points of IDA.

        Args:
            shot: Shot number being plotted.
            fit_input: The shot's staged fit input.

        Returns:
            One (mask, color, label) triple over every point.
        """
        mask_all = np.ones(fit_input.x.shape[1], dtype=bool)
        return [(mask_all, "tab:blue", "IDA fit points")]


def _ida_slice_mask(ds_shot: xr.Dataset) -> np.ndarray:
    """Mark the grid times with an IDA slice, those with any Te point.

    Args:
        ds_shot: One shot's dataset, shot dim squeezed out, with the IDA readings.

    Returns:
        (n_t,) True at the slices.
    """
    te_present = ds_shot["ida_t_e"].notnull()
    has_slice = te_present.any("ida_point")
    return has_slice.values


def _screened_ida_rows(
    ds_shot: xr.Dataset, slice_times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the IDA rows at the slice times in the fit units, with the points and slices no fit may use emptied.

    A point whose value or error is not finite and positive is dropped, separately for Te and ne.
    A slice is dropped whole when no point with a finite psi_N holds a usable Te or a usable ne,
    since the stack stage uses a slice only with both profiles.
    A point with a large error is kept.

    Args:
        ds_shot: One shot's dataset, shot dim squeezed out, with the IDA readings.
        slice_times: Grid times of the IDA slices [s].

    Returns:
        (psi_n_rows, te_y, te_err, ne_y, ne_err, mask_slice_dropped):
        the (n_slices, n_points) rows, NaN at the dropped points and slices,
        and the (n_slices,) mask of the slices dropped whole.
    """
    psi_n_rows = channel_rows_at_times(ds_shot["ida_psi_n"], slice_times)
    te_y, te_err, ne_y, ne_err = channel_fit_rows(ds_shot, slice_times, prefix="ida")
    with np.errstate(invalid="ignore"):
        mask_te_usable = (te_y > 0) & (te_err > 0)
        mask_ne_usable = (ne_y > 0) & (ne_err > 0)
    mask_te_usable &= np.isfinite(te_y) & np.isfinite(te_err)
    mask_ne_usable &= np.isfinite(ne_y) & np.isfinite(ne_err)
    te_y[~mask_te_usable] = np.nan
    te_err[~mask_te_usable] = np.nan
    ne_y[~mask_ne_usable] = np.nan
    ne_err[~mask_ne_usable] = np.nan

    mask_psi_n_finite = np.isfinite(psi_n_rows)
    mask_te_located = mask_te_usable & mask_psi_n_finite
    mask_ne_located = mask_ne_usable & mask_psi_n_finite
    has_te = mask_te_located.any(axis=1)
    has_ne = mask_ne_located.any(axis=1)
    mask_slice_dropped = ~has_te | ~has_ne
    for rows in (te_y, te_err, ne_y, ne_err):
        rows[mask_slice_dropped] = np.nan
    return psi_n_rows, te_y, te_err, ne_y, ne_err, mask_slice_dropped


def _retrieve(
    shot: int,
    efit_tree: str,
    run_methods: list[str],
    custom_methods: list,
) -> xr.Dataset | None:
    """Run one disruption-py retrieval of a shot on the DISPY EFIT and its 1 kHz timebase.

    Only the custom methods run, selected by name.
    Selected by column, the disruption-py built-ins serving the same columns would run too, and they interpolate.

    Args:
        shot: Shot number.
        efit_tree: The DISPY EFIT tree of the shot (dispy_efit_tree).
        run_methods: Names of the physics methods to run.
        custom_methods: The custom physics methods, or classes holding them.

    Returns:
        The retrieval on dims (shot, time), or None when disruption-py returned nothing.
    """
    retrieval_settings = RetrievalSettings(
        run_methods=run_methods,
        custom_physics_methods=custom_methods,
        efit_nickname_setting=efit_tree,
        time_setting=Uniform1kHzTimeSetting(),
        only_requested_columns=False,
    )
    return retrieve_shot(Tokamak.D3D, shot, retrieval_settings)


def _retrieval_failure(shot: int, ds: xr.Dataset | None, label: str) -> str | None:
    """Describe why a retrieval of a shot failed, from the errors its hooks kept (retrieval_failure_reason).

    A lost data server raises OSError there, so the next run retries the shot.
    No data without a kept error raises OSError too.
    Outside the hooks disruption-py fails at the SQL read of the disruption time,
    at the closing of the trees, both links to a server, or on a fault in disruption-py, which its log names.
    The timebase hook raises on an EFIT too short for the two grid times the setup needs.

    Args:
        shot: Shot number.
        ds: What the retrieval returned.
        label: What the retrieval reads, for the reason.

    Returns:
        None when the retrieval succeeded, else the reason to record.

    Raises:
        OSError: If disruption-py returned no data and no hook raised.
    """
    failure_reason = retrieval_failure_reason(shot)
    if failure_reason is None and ds is None:
        raise OSError(
            f"Shot {shot}: disruption-py returned no {label} and no hook raised, see the log"
        )
    return failure_reason
