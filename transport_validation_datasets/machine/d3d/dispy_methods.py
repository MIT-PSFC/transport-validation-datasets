"""Custom disruption-py physics methods, EFIT tree and timebase for the DIII-D dataset.

Written against the PyPI disruption-py 0.14.0 API (params.mds_conn) and passed in through RetrievalSettings,
so nothing in disruption-py is patched.
Every EFIT signal comes from the DISPY run of the shot, the 1 kHz disruption-efit (dispy_efit_tree).
"""

import numpy as np
from disruption_py.core.physics_method.decorator import physics_method
from disruption_py.core.physics_method.params import PhysicsMethodParams
from disruption_py.inout.sql import ShotDatabase
from disruption_py.machine.tokamak import Tokamak
from disruption_py.settings import TimeSettingParams
from loguru import logger

from transport_validation_datasets.dispy_utils import (
    ABSENT_RECORD_ERRORS,
    UniformTimebaseSetting,
    efit_geqdsk_dataset,
    injected_power,
    keep_retrieval_errors,
)
from transport_validation_datasets.machine.generic import (
    UNIFORM_TIMEBASE_DT,
    normalized_beta,
    orient_signal,
    signal_on_grid,
    snap_signals_to_grid,
    snap_to_grid,
)

# Major radius EFIT gives the vacuum toroidal field at (its rzero), the store's r0 [m]
R0 = 1.6955
# A shot whose EFIT rzero is further than this from R0 is refused, bcentr would be quoted elsewhere [m]
R0_TOLERANCE = 1e-4

# A shot whose EFIT median step exceeds this is not a 1 kHz reconstruction and is skipped [ms]
EFIT_MAX_STEP_MS = 1.5
# EFIT slices with a chi-squared above this are invalid, the cut of disruption-py's get_efit_parameters
EFIT_CHISQ_MAX = 50.0

# Store geometry
BOUNDARY_NODES = ["aminor", "rsurf", "kappa", "tritop", "tribot"]
# A-eqdsk nodes the normalized beta is built from (normalized_beta): stored energy [J], volume [m^3],
# minor radius [m], the vacuum field bcentr at rcentr = R0 [T] and the reconstructed current [A]
NORMALIZED_BETA_NODES = ["wmhd", "volume", "aminor", "bcentr", "ipmhd"]
# Every a-eqdsk node the store reads, a slice with any of them not finite is invalid (_efit_slices)
A_FILE_NODES = NORMALIZED_BETA_NODES + [
    node for node in BOUNDARY_NODES if node not in NORMALIZED_BETA_NODES
]

# GEQDSK block name -> g-file node of the EFIT tree, each (n_t, ...) on the a-file times
GEQDSK_NODES = {
    "rmagx": r"\top.results.geqdsk:rmaxis",
    "zmagx": r"\top.results.geqdsk:zmaxis",
    "simagx": r"\top.results.geqdsk:ssimag",
    "sibdry": r"\top.results.geqdsk:ssibry",
    "bcentr": r"\top.results.geqdsk:bcentr",
    "current": r"\top.results.geqdsk:cpasma",
    "fpol": r"\top.results.geqdsk:fpol",
    "pres": r"\top.results.geqdsk:pres",
    "ffprime": r"\top.results.geqdsk:ffprim",
    "pprime": r"\top.results.geqdsk:pprime",
    "qpsi": r"\top.results.geqdsk:qpsi",
    "psirz": r"\top.results.geqdsk:psirz",
    "rbdry": r"\top.results.geqdsk:rbbbs",
    "zbdry": r"\top.results.geqdsk:zbbbs",
}


def dispy_efit_tree(database: ShotDatabase, shot: int, runtag: str) -> str:
    """Find the EFIT tree of the latest run of a shot under a code_rundb runtag (DISPY, the 1 kHz disruption-efit).

    The DIII-D nickname of disruption-py falls back to the 50 Hz efit01 when the runtag has no run,
    and forces runtag DIS under pytest.
    This raises instead, so no shot is built on another EFIT.

    Args:
        database: The DIII-D SQL database (disruption_py.workflow.get_database).
        shot: Shot number.
        runtag: code_rundb runtag of the EFIT runs (D3DSettings.runtag).

    Returns:
        The tree name, such as EFIT07.

    Raises:
        ConnectionError: If the query raised,
            since its text is fixed and only the link to the database or its configuration can fail.
        ValueError: If the shot has no run under the runtag.
    """
    query = (
        f"select tree from code_rundb.dbo.plasmas where shot = {int(shot)} "
        f"and runtag = '{runtag}' and deleted = 0 order by idx"
    )
    # The pandas query reads through the pool of the SQLAlchemy engine, not a pyodbc connection held by the thread
    try:
        efit_runs = database.query(query, use_pandas=True)
    except Exception as error:
        raise ConnectionError(
            f"Shot {shot}: the code_rundb query raised {error!r}"
        ) from error
    if efit_runs.empty:
        raise ValueError(f"Shot {shot} has no EFIT run under runtag {runtag}")
    efit_tree_latest = efit_runs["tree"].iloc[-1]
    efit_tree = str(efit_tree_latest)
    logger.info(f"Shot {shot}: EFIT tree {efit_tree} (runtag {runtag})")
    return efit_tree


class Uniform1kHzTimeSetting(UniformTimebaseSetting):
    """Uniform 1 kHz timebase [s] from 0 to the end of the EFIT.

    Raises when the EFIT is slower than 1 kHz or a single slice, the marks of a reconstruction that is not DISPY.
    """

    @keep_retrieval_errors
    def efit_end_time(self, params: TimeSettingParams) -> float:
        """Read the last a-file time of the DISPY EFIT [s].

        Args:
            params: Parameters needed to retrieve the timebase.

        Returns:
            The end time [s].

        Raises:
            ValueError: If the EFIT has a single slice or a median step above EFIT_MAX_STEP_MS,
                or its last time is not finite or not past the first step of the grid from 0.
        """
        efit_time_ms = np.atleast_1d(
            params.mds_conn.get_data(r"\efit_a_eqdsk:atime", tree_name="_efit_tree")
        )
        if efit_time_ms.size < 2:
            raise ValueError(
                f"Shot {params.shot_id}: {efit_time_ms.size} EFIT slice, not a 1 kHz reconstruction"
            )
        efit_steps_ms = np.diff(efit_time_ms)
        efit_step_median_ms = np.median(efit_steps_ms)
        if efit_step_median_ms > EFIT_MAX_STEP_MS:
            raise ValueError(
                f"Shot {params.shot_id}: median EFIT step {efit_step_median_ms:.1f} ms, not a 1 kHz reconstruction"
            )
        efit_end_ms = np.max(efit_time_ms)
        end_time = float(efit_end_ms) / 1e3
        # Fewer than two grid times would fail the setup of disruption-py outside the hooks
        if not end_time >= UNIFORM_TIMEBASE_DT:
            raise ValueError(
                f"Shot {params.shot_id}: last EFIT time {end_time} s, no 1 kHz grid from 0 to it"
            )
        return end_time


def _efit_slices(
    params: PhysicsMethodParams,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Read the EFIT slice times, the A_FILE_NODES, and the mask of the valid slices.

    A slice is valid when its chi-squared is within EFIT_CHISQ_MAX and every one of A_FILE_NODES is finite,
    so the store never holds a usable reconstruction with a NaN scalar.
    Reads the DIII-D a-eqdsk node names only. The a-file-format names in the same tree are NID
    aliases, and about half of them point at a different quantity.

    Args:
        params: disruption-py physics method parameters for the shot.

    Returns:
        (efit_time, mask_valid, signals): the (n_eq,) slice times [s], the (n_eq,) mask of the valid ones,
        and the (n_eq,) values of each of A_FILE_NODES.
    """
    efit_time_ms = params.mds_conn.get_data(
        r"\efit_a_eqdsk:atime", tree_name="_efit_tree"
    )
    efit_time = efit_time_ms / 1e3
    chisq = params.mds_conn.get_data(r"\efit_a_eqdsk:chisq", tree_name="_efit_tree")
    mask_valid = chisq <= EFIT_CHISQ_MAX
    signals = {}
    for node in A_FILE_NODES:
        values = params.mds_conn.get_data(
            rf"\efit_a_eqdsk:{node}", tree_name="_efit_tree"
        )
        signals[node] = np.asarray(values, dtype=float)
        mask_node_finite = np.isfinite(signals[node])
        mask_valid &= mask_node_finite
    return efit_time, mask_valid, signals


def _efit_signals(
    params: PhysicsMethodParams, nodes: list[str]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read a-eqdsk nodes of A_FILE_NODES on the EFIT timebase, NaN on the invalid slices (_efit_slices).

    Args:
        params: disruption-py physics method parameters for the shot.
        nodes: A-eqdsk node names, each one of A_FILE_NODES.

    Returns:
        (efit_time, signals): the (n_eq,) slice times [s] and the (n_eq,) values of each node.
    """
    efit_time, mask_valid, signals_a_file = _efit_slices(params)
    signals = {}
    for node in nodes:
        values = signals_a_file[node]
        values[~mask_valid] = np.nan
        signals[node] = values
    return efit_time, signals


class D3DMethods:
    """Signals the dataset needs that disruption-py 0.14 has no built-in for, or no usable one.

    Every measured 0D signal is placed on the timebase causally (signal_on_grid), never interpolated,
    so no grid time draws on a later sample.
    The EFIT scalars and the GEQDSK block are snapped onto the timebase without interpolation (snap_to_grid),
    NaN between the slices, and the workflow holds them from the last usable reconstruction.
    The disruption-py built-ins interpolate, so the EFIT scalars and the plasma current are read here too.
    """

    @staticmethod
    @physics_method(columns=["ip_measured"], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_plasma_current(params: PhysicsMethodParams):
        """Retrieve the measured plasma current [A] (PTDATA ip), signed.

        The node of the built-in get_ip_parameters, which interpolates it.
        The stored ip is the EFIT current (DataWorkflow.add_equilibrium_signals),
        and this one is read only to compare with it (current_mismatch_note).

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {"ip_measured": (n_t,)} on the timebase.
        """
        ip, ip_time_ms = params.mds_conn.get_data_with_dims(
            f"ptdata('ip', {params.shot_id})"
        )
        ip_time = ip_time_ms / 1e3
        ip_on_timebase = signal_on_grid(ip_time, ip, params.times)
        return {"ip_measured": ip_on_timebase}

    @staticmethod
    @physics_method(columns=["wmhd", "volume", "beta_tor_norm"], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_efit_scalars(params: PhysicsMethodParams):
        """Retrieve the stored energy, plasma volume, and normalized beta of the DISPY EFIT, on the grid times its slices are snapped to.

        NaN between the slices and on the invalid ones (_efit_slices),
        DataWorkflow.add_equilibrium_signals holds them from the last usable reconstruction.
        wmhd is the node of the built-in get_efit_parameters, which interpolates it.
        beta_tor_norm is built as IMAS defines it from the stored energy and volume of the reconstruction,
        not read from the tree betan, which normalizes with the vacuum field at rout
        and which disruption-py's built-in serves under the column name beta_n.

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {"wmhd", "volume", "beta_tor_norm": (n_t,)} on the timebase.
        """
        efit_time, signals = _efit_signals(params, NORMALIZED_BETA_NODES)
        beta_tor_norm = normalized_beta(
            signals["wmhd"],
            signals["volume"],
            signals["aminor"],
            signals["bcentr"],
            signals["ipmhd"],
        )
        scalars = {
            "wmhd": signals["wmhd"],
            "volume": signals["volume"],
            "beta_tor_norm": beta_tor_norm,
        }
        return snap_signals_to_grid(params.shot_id, efit_time, scalars, params.times)

    @staticmethod
    @physics_method(columns=["n_e_line_average"], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_line_average_density(params: PhysicsMethodParams):
        r"""Line-averaged electron density [m^-3], \density of the DISPY EFIT tree, else the PCS estimate dssdenest.

        The fallback is read when the tree has no \density record (ABSENT_RECORD_ERRORS),
        the record is empty, or it holds no finite positive value.
        Replaces the built-in get_density_parameters, which falls back to \d3d::denv2,
        and that reads about 3x higher. dssdenest [1e19 m^-3] matches \density within 1 percent where both exist.

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {"n_e_line_average": (n_t,)} on the timebase.
        """
        try:
            density_cm3, density_time_ms = params.mds_conn.get_data_with_dims(
                r"\density", tree_name="_efit_tree"
            )
        except ABSENT_RECORD_ERRORS:
            density_cm3 = None
        # An empty record reads as None, as on the EFIT04 trees of 195015 and 195043
        if density_cm3 is None:
            density = np.array([np.nan])
        else:
            density = density_cm3 * 1e6
        mask_density_finite = np.isfinite(density)
        mask_density_positive = density > 0
        mask_density_usable = mask_density_finite & mask_density_positive
        if not mask_density_usable.any():
            params.logger.warning("EFIT tree has no density, using PCS dssdenest")
            density_1e19, density_time_ms = params.mds_conn.get_data_with_dims(
                f"ptdata('dssdenest', {params.shot_id})"
            )
            density = density_1e19 * 1e19
        density_time = density_time_ms / 1e3
        n_e_line_average = signal_on_grid(density_time, density, params.times)
        return {"n_e_line_average": n_e_line_average}

    @staticmethod
    @physics_method(columns=["p_rad"], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_radiated_power(params: PhysicsMethodParams):
        r"""Total radiated power [W] including the divertor, \bolom::prad_tot of the standard bolometer analysis.

        Sampled every 4 ms, from raw channels smoothed by a centered 50 ms boxcar applied twice (non-causal),
        so it is not smoothed further.
        Its units label reads MW, but the values are W (they match the built-in pwrmix to a few percent).
        Replaces the built-in pwrmix,
        a causal 10 ms sum of the 48 raw channels that resolves ELMs and goes negative.

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {"p_rad": (n_t,)} on the timebase.
        """
        p_rad, p_rad_time_ms = params.mds_conn.get_data_with_dims(
            r"\top.prad_01.prad:prad_tot", tree_name="bolom"
        )
        p_rad_time = p_rad_time_ms / 1e3
        p_rad_on_timebase = signal_on_grid(p_rad_time, p_rad, params.times)
        return {"p_rad": p_rad_on_timebase}

    @staticmethod
    @physics_method(columns=["p_nbi", "p_ech", "p_helicon"], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_heating_powers(params: PhysicsMethodParams):
        """Injected neutral beam, electron cyclotron, and helicon powers [W].

        The beam and electron cyclotron nodes are those of the built-in get_power_parameters,
        which also rebuilds pwrmix from the 48 raw bolometer channels and P_oh from vloopb,
        so a bolometer failure there would NaN p_nbi and skip the shot.
        The helicon (476 MHz fast wave) power is the net launched power,
        forward minus reflected summed over both couplers [W, on a ms timebase].
        Shots before the helicon was installed have no such node and read 0.

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {"p_nbi", "p_ech", "p_helicon": (n_t,)} on the timebase.
        """
        p_nbi_kW = injected_power(params, r"\top.nb:pinj", "d3d", time_scale=1e-3)
        p_nbi = p_nbi_kW * 1e3
        p_ech = injected_power(params, r"\top.ech.total:echpwrc", "rf", time_scale=1e-3)
        p_helicon = injected_power(params, r"\top.twa:twapwr", "rf", time_scale=1e-3)
        return {"p_nbi": p_nbi, "p_ech": p_ech, "p_helicon": p_helicon}

    @staticmethod
    @physics_method(columns=BOUNDARY_NODES, tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_boundary_parameters(params: PhysicsMethodParams):
        """Retrieve the boundary minor radius, geometric axis R, elongation and triangularities of the DISPY EFIT.

        Snapped onto the grid times of its slices like get_efit_scalars.

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            {BOUNDARY_NODES: (n_t,)} on the timebase.
        """
        efit_time, signals = _efit_signals(params, BOUNDARY_NODES)
        return snap_signals_to_grid(params.shot_id, efit_time, signals, params.times)

    @staticmethod
    @physics_method(columns=[*GEQDSK_NODES.keys()], tokamak=Tokamak.D3D)
    @keep_retrieval_errors
    def get_geqdsk_parameters(params: PhysicsMethodParams):
        """Retrieve the full GEQDSK reconstruction of the DISPY EFIT, snapped onto the timebase without interpolation.

        The g-file nodes share the a-file times (ms in the tree).
        An invalid slice (_efit_slices) is NaN, so usable_reconstructions drops it.
        rzero is stored per slice but is the machine constant R0, so it is taken as one scalar,
        and a shot whose rzero is further than R0_TOLERANCE from R0 raises.
        The limiter is one (n, 2) array of R and Z.
        Any (0, 0) padding of the boundary and limiter contours becomes NaN (dispy_utils.efit_geqdsk_dataset).

        Args:
            params: disruption-py physics method parameters for the shot.

        Returns:
            Dataset with every GEQDSK_NODES signal plus grids and limiter,
            the COCOS number as its "cocos" attribute.

        Raises:
            ValueError: If the median rzero is further than R0_TOLERANCE from R0.
        """
        efit_time, mask_valid, _ = _efit_slices(params)
        r_grid = np.atleast_2d(
            params.mds_conn.get_data(r"\top.results.geqdsk:r", tree_name="_efit_tree")
        )[0]
        z_grid = np.atleast_2d(
            params.mds_conn.get_data(r"\top.results.geqdsk:z", tree_name="_efit_tree")
        )[0]
        rcentr_slices = params.mds_conn.get_data(
            r"\top.results.geqdsk:rzero", tree_name="_efit_tree"
        )
        rcentr_median = np.nanmedian(rcentr_slices)
        rcentr = float(rcentr_median)
        # The store gives r0 as R0, so bcentr must be quoted there
        rcentr_offset = abs(rcentr - R0)
        if not rcentr_offset <= R0_TOLERANCE:
            raise ValueError(
                f"Shot {params.shot_id}: EFIT rzero {rcentr} m, not R0 {R0} m"
            )
        limiter = np.asarray(
            params.mds_conn.get_data(
                r"\top.results.geqdsk:lim", tree_name="_efit_tree"
            ),
            dtype=float,
        )
        # (n, 2) rows of R and Z, whichever way the tree lays them out
        if limiter.ndim == 2 and limiter.shape[0] == 2 and limiter.shape[1] != 2:
            limiter = limiter.T
        limiter_rows = limiter.reshape(-1, 2)

        # Every one of these is needed to build a GEQDSK.
        # A missing node raises here and fails the shot with that error (keep_retrieval_errors).
        geqdsk_data = {
            name: np.asarray(
                params.mds_conn.get_data(node, tree_name="_efit_tree"), dtype=float
            )
            for name, node in GEQDSK_NODES.items()
        }
        geqdsk_data = orient_signal(geqdsk_data, efit_time)
        for values in geqdsk_data.values():
            values[~mask_valid] = np.nan

        geqdsk_data["psirz"] = geqdsk_data["psirz"].astype(np.float32)
        ds_geqdsk = efit_geqdsk_dataset(
            params,
            efit_time,
            r_grid,
            z_grid,
            rcentr,
            geqdsk_data,
            limiter_rows[:, 0],
            limiter_rows[:, 1],
        )
        return snap_to_grid(ds_geqdsk, params.times)
