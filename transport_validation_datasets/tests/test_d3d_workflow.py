"""Tests for the DIII-D workflow.

The fast tests cover the IDA database priority and file reader, the strict DISPY EFIT selection and timebase,
the EFIT, GEQDSK, density and heating physics methods on stub connections,
and the mapping of IDA slices onto rho_tor_norm on a synthetic equilibrium.
The slow test pulls one real shot, so it needs the IDA databases and the DIII-D data servers (omega):

    uv run pytest -m slow transport_validation_datasets/tests/test_d3d_workflow.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from disruption_py.core.physics_method.params import PhysicsMethodParams
from disruption_py.inout.mds import mdsExceptions
from disruption_py.machine.tokamak import Tokamak
from disruption_py.settings import TimeSettingParams

from transport_validation_datasets.dispy_utils import _register_verbose_level
from transport_validation_datasets.machine.d3d.d3d_dataset import (
    D3DDataWorkflow,
)
from transport_validation_datasets.machine.d3d.dispy_methods import (
    A_FILE_NODES,
    D3DMethods,
    Uniform1kHzTimeSetting,
    dispy_efit_tree,
)
from transport_validation_datasets.machine.d3d.ida import (
    IdaDatabase,
    find_ida_path,
    find_ida_shots,
    ida_dataset,
)
from transport_validation_datasets.machine.generic import make_uniform_1kHz_timebase

IDA_DIR = Path("/fusion/projects/results/ida-results/HBP_database")


def test_ida_databases_priority_wildcards_shotlists_and_union(tmp_path):
    """The first database with a file wins, wildcards match VVUQ-style names, a database with a shotlist
    serves only its shots, and the default shotlist is the union of what every database serves.
    Of several files of a shot in one database the one with the most time slices wins,
    and an unreadable one never does."""
    primary = tmp_path / "primary"
    fallback = tmp_path / "fallback"
    wild = tmp_path / "wild"
    general = tmp_path / "general"
    for directory in [primary, fallback, wild, general]:
        directory.mkdir()
    databases = [
        IdaDatabase(str(primary / "IDA_{shot}_.cdf")),
        IdaDatabase(str(fallback / "ida{shot}.nc")),
        IdaDatabase(str(wild / "IDA_{shot}_*_.cdf")),
        IdaDatabase(str(general / "IDA_{shot}_.cdf"), shots=frozenset({2, 5})),
    ]
    files = [
        primary / "IDA_2_.cdf",
        fallback / "ida1.nc",
        fallback / "ida2.nc",
        wild / "IDA_4_0.2_4.0_.cdf",
        general / "IDA_2_.cdf",
        general / "IDA_5_.cdf",
        general / "IDA_6_.cdf",
    ]
    for path in files:
        path.touch()
    # Window files of shot 7, the first by name unreadable and the second with fewer slices
    (wild / "IDA_7_0.5_1.0_.cdf").touch()
    for name, n_slices in (("IDA_7_1.0_2.0_.cdf", 2), ("IDA_7_3.0_4.0_.cdf", 3)):
        slice_times = np.arange(n_slices, dtype=float)
        window_file = xr.Dataset(coords={"time": slice_times})
        window_file.to_netcdf(wild / name)

    assert find_ida_path(7, databases) == wild / "IDA_7_3.0_4.0_.cdf"
    assert find_ida_path(2, databases) == primary / "IDA_2_.cdf"
    assert find_ida_path(1, databases) == fallback / "ida1.nc"
    assert find_ida_path(3, databases) is None
    assert find_ida_path(4, databases) == wild / "IDA_4_0.2_4.0_.cdf"
    assert find_ida_path(5, databases) == general / "IDA_5_.cdf"
    assert find_ida_path(6, databases) is None
    assert find_ida_shots(databases) == [1, 2, 4, 5, 7]


class _StubDatabase:
    """Answers the code_rundb query with fixed tree rows, or raises the given error, and records the query."""

    def __init__(self, trees, error=None):
        self.trees = trees
        self.error = error
        self.queries = []

    def query(self, query, use_pandas=True):
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return pd.DataFrame({"tree": self.trees})


def test_dispy_efit_tree_takes_latest_run_and_raises_without_one():
    """The latest run of the runtag is the EFIT tree, a shot without one fails instead of falling back to efit01,
    and a failed query is a lost connection rather than a missing run."""
    database = _StubDatabase(["EFIT04", "EFIT07"])

    tree = dispy_efit_tree(database, 199051, "DISPY")

    assert tree == "EFIT07"
    assert "runtag = 'DISPY'" in database.queries[0]
    database_without_run = _StubDatabase([])
    with pytest.raises(ValueError, match="no EFIT run under runtag DISPY"):
        dispy_efit_tree(database_without_run, 199051, "DISPY")
    database_dropped = _StubDatabase([], error=RuntimeError("socket closed"))
    with pytest.raises(ConnectionError):
        dispy_efit_tree(database_dropped, 199051, "DISPY")


class _StubEfitConnection:
    """Serves one atime array [ms] for every get_data call."""

    def __init__(self, atime_ms):
        self.atime_ms = atime_ms

    def get_data(self, path, tree_name=None):
        return self.atime_ms


def _time_params(atime_ms) -> TimeSettingParams:
    connection = _StubEfitConnection(atime_ms)
    return TimeSettingParams(
        shot_id=199051,
        mds_conn=connection,
        database=None,
        disruption_time=None,
        tokamak=Tokamak.D3D,
    )


def test_time_setting_is_1khz_to_the_efit_end_and_rejects_slow_efit():
    """A 1 kHz EFIT gives the uniform timebase out to its last slice, a 50 Hz one (not DISPY) fails the shot."""
    atime_1khz_ms = np.arange(100.0, 5001.0)
    times = Uniform1kHzTimeSetting().get_times(_time_params(atime_1khz_ms))

    assert times[0] == 0.0
    assert times[-1] == pytest.approx(5.0)
    np.testing.assert_allclose(np.diff(times), 1e-3, atol=1e-6)
    atime_50hz_ms = np.arange(100.0, 5001.0, 20.0)
    with pytest.raises(ValueError, match="not a 1 kHz reconstruction"):
        Uniform1kHzTimeSetting().get_times(_time_params(atime_50hz_ms))


class _StubEfitScalarConnection:
    """Serves 1 kHz a-eqdsk nodes over 100-200 ms, with wmhd counting the slices.

    Slice 20 fails chisq, and slice 30 has no kappa.
    """

    def __init__(self):
        n_slices = 101
        self.nodes = {
            "atime": np.arange(100.0, 201.0),
            "chisq": np.full(n_slices, 5.0),
            "wmhd": np.arange(n_slices, dtype=float),
            "volume": np.full(n_slices, 20.0),
            "aminor": np.full(n_slices, 0.6),
            "bcentr": np.full(n_slices, -2.0),
            "ipmhd": np.full(n_slices, 1.2e6),
            "rsurf": np.full(n_slices, 1.7),
            "kappa": np.full(n_slices, 1.8),
            "tritop": np.full(n_slices, 0.4),
            "tribot": np.full(n_slices, 0.5),
        }
        self.nodes["chisq"][20] = 100.0
        self.nodes["kappa"][30] = np.nan

    def get_data(self, path, tree_name=None):
        node = path.split(":")[-1]
        return self.nodes[node].copy()


def test_efit_scalars_on_their_slices_and_nan_on_invalid_ones():
    """Each slice is placed on its own grid time,
    and a slice failing chisq or missing an a-file scalar of the store is NaN there.
    The workflow holds the last usable reconstruction over it (DataWorkflow.add_equilibrium_signals)."""
    _register_verbose_level()
    connection = _StubEfitScalarConnection()
    times = connection.nodes["atime"] / 1e3
    params = PhysicsMethodParams(
        shot_id=199051,
        tokamak=Tokamak.D3D,
        disruption_time=None,
        mds_conn=connection,
        times=times,
    )

    wmhd = D3DMethods.get_efit_scalars(params=params)["wmhd"]

    wmhd_expected = np.arange(101.0)
    wmhd_expected[20] = np.nan
    wmhd_expected[30] = np.nan
    np.testing.assert_allclose(wmhd, wmhd_expected)


class _StubDensityConnection:
    """Serves \\density [cm^-3] and PTDATA dssdenest [1e19 m^-3], both on 0-1000 ms.

    \\density raises TreeNODATA when density_cm3 is "absent",
    and reads as None, as mdsthin returns an empty record, when density_cm3 is None.
    """

    def __init__(self, density_cm3):
        self.density_cm3 = density_cm3
        self.time_ms = np.linspace(0.0, 1000.0, 11)

    def get_data_with_dims(self, path, tree_name=None):
        if path == r"\density":
            if self.density_cm3 == "absent":
                raise mdsExceptions.TreeNODATA()
            if self.density_cm3 is None:
                return None, None
            return np.full(self.time_ms.size, self.density_cm3), self.time_ms
        assert "dssdenest" in path
        return np.full(self.time_ms.size, 5.0), self.time_ms


def _line_average_density(density_cm3) -> np.ndarray:
    # disruption-py's physics_method decorator logs at the VERBOSE level
    _register_verbose_level()
    times = np.linspace(0.1, 0.9, 5)
    connection = _StubDensityConnection(density_cm3)
    params = PhysicsMethodParams(
        shot_id=199264,
        tokamak=Tokamak.D3D,
        disruption_time=None,
        mds_conn=connection,
        times=times,
    )
    return D3DMethods.get_line_average_density(params=params)["n_e_line_average"]


def test_line_average_density_falls_back_to_pcs_estimate():
    """\\density [cm^-3] where the DISPY tree has it, else dssdenest [1e19 m^-3]:
    no record (199264), an empty record (195015), NaN, or zeros."""
    np.testing.assert_allclose(_line_average_density(4e13), 4e19)
    np.testing.assert_allclose(_line_average_density("absent"), 5e19)
    np.testing.assert_allclose(_line_average_density(None), 5e19)
    np.testing.assert_allclose(_line_average_density(np.nan), 5e19)
    np.testing.assert_allclose(_line_average_density(0.0), 5e19)


class _StubGeqdskConnection:
    """Serves a DISPY EFIT of four 1 kHz slices over 100-103 ms, the third failing chisq.

    psi = r + 10 z, so the flux map's orientation shows,
    the boundary is padded with (0, 0) points as EFIT pads it,
    and the limiter is stored as two rows of R and Z with one padding point.
    """

    def __init__(self):
        n_t, n_psi = 4, 5
        self.r_grid = np.linspace(1.0, 2.4, 3)
        self.z_grid = np.linspace(-1.2, 1.2, 4)
        z_mesh, r_mesh = np.meshgrid(self.z_grid, self.r_grid, indexing="ij")
        # MDS returns psirz (T, z, r)
        psi_zr = r_mesh + 10.0 * z_mesh
        boundary_r = np.array([1.2, 2.2, 2.2, 1.2, 0.0, 0.0])
        boundary_z = np.array([-1.0, -1.0, 1.0, 1.0, 0.0, 0.0])
        geqdsk = {
            "rmaxis": np.full(n_t, 1.7),
            "zmaxis": np.zeros(n_t),
            "ssimag": np.full(n_t, -0.5),
            "ssibry": np.full(n_t, 0.1),
            "bcentr": np.full(n_t, -2.0),
            "cpasma": np.full(n_t, 1.2e6),
            "fpol": np.full((n_t, n_psi), -3.4),
            "pres": np.tile(np.linspace(1e5, 0.0, n_psi), (n_t, 1)),
            "ffprim": np.zeros((n_t, n_psi)),
            "pprime": np.full((n_t, n_psi), -1e5),
            "qpsi": np.tile(np.linspace(1.0, 4.0, n_psi), (n_t, 1)),
            "psirz": np.repeat(psi_zr[None], n_t, axis=0),
            "rbbbs": np.tile(boundary_r, (n_t, 1)),
            "zbbbs": np.tile(boundary_z, (n_t, 1)),
        }
        self.nodes = {
            r"\efit_a_eqdsk:atime": np.arange(100.0, 104.0),
            r"\efit_a_eqdsk:chisq": np.array([5.0, 5.0, 100.0, 5.0]),
            **{rf"\efit_a_eqdsk:{node}": np.ones(n_t) for node in A_FILE_NODES},
            r"\top.results.geqdsk:r": self.r_grid,
            r"\top.results.geqdsk:z": self.z_grid,
            r"\top.results.geqdsk:rzero": np.full(n_t, 1.6955),
            r"\top.results.geqdsk:lim": np.array(
                [[1.0, 2.4, 2.4, 1.0, 0.0], [-1.3, -1.3, 1.3, 1.3, 0.0]]
            ),
            **{
                rf"\top.results.geqdsk:{name}": values
                for name, values in geqdsk.items()
            },
        }

    def get_data(self, path, tree_name=None):
        return np.array(self.nodes[path], dtype=float)


def test_geqdsk_block_masks_failed_slices_and_contour_padding():
    """The flux map lands (t, r, z), the slice failing chisq is NaN,
    and the padding of the boundary and the limiter is NaN with the limiter rows read as R and Z."""
    _register_verbose_level()
    connection = _StubGeqdskConnection()
    params = PhysicsMethodParams(
        shot_id=199051,
        tokamak=Tokamak.D3D,
        disruption_time=None,
        mds_conn=connection,
        times=make_uniform_1kHz_timebase(0.103),
    )

    ds = D3DMethods.get_geqdsk_parameters(params=params)

    slice_rows = [
        int(np.argmin(np.abs(params.times - t))) for t in (0.1, 0.101, 0.102, 0.103)
    ]
    simagx = ds["simagx"].values[slice_rows]
    np.testing.assert_allclose(simagx[[0, 1, 3]], -0.5)
    assert np.isnan(simagx[2])
    assert int(np.isfinite(ds["simagx"].values).sum()) == 3
    psirz = ds["psirz"].values[slice_rows[0]]
    r_mesh, z_mesh = np.meshgrid(connection.r_grid, connection.z_grid, indexing="ij")
    np.testing.assert_allclose(psirz, r_mesh + 10.0 * z_mesh)
    rbdry = ds["rbdry"].values[slice_rows[0]]
    assert np.isfinite(rbdry[:4]).all()
    assert np.isnan(rbdry[4:]).all()
    np.testing.assert_allclose(ds["rlim"].values, [1.0, 2.4, 2.4, 1.0, np.nan])
    np.testing.assert_allclose(ds["zlim"].values, [-1.3, -1.3, 1.3, 1.3, np.nan])
    assert float(ds["rcentr"]) == pytest.approx(1.6955)


class _StubHeatingConnection:
    """Serves pinj [kW] over 100-300 ms and an echpwrc [W] closed by a stray t = 0 sample, both on ms clocks.

    The helicon node does not exist, as on shots before the helicon was installed.
    """

    def get_data_with_dims(self, path, tree_name=None):
        if path == r"\top.nb:pinj":
            time_ms = np.arange(100.0, 301.0)
            return np.full(time_ms.size, 2000.0), time_ms
        if path == r"\top.twa:twapwr":
            raise mdsExceptions.TreeNNF()
        time_ms = np.append(np.arange(150.0, 251.0), 0.0)
        power = np.append(np.full(time_ms.size - 1, 5e5), 9e9)
        return power, time_ms


def test_heating_powers_zero_outside_their_records():
    """pinj comes in W, the stray t = 0 sample closing echpwrc is dropped rather than placed,
    and a shot without the helicon node has zero helicon power."""
    _register_verbose_level()
    times = make_uniform_1kHz_timebase(0.4)
    params = PhysicsMethodParams(
        shot_id=199051,
        tokamak=Tokamak.D3D,
        disruption_time=None,
        mds_conn=_StubHeatingConnection(),
        times=times,
    )

    powers = D3DMethods.get_heating_powers(params=params)

    mask_beams = (times >= 0.1005) & (times <= 0.3)
    np.testing.assert_allclose(powers["p_nbi"][mask_beams], 2e6)
    assert (powers["p_nbi"][times < 0.0995] == 0.0).all()
    mask_ech = (times >= 0.1505) & (times <= 0.25)
    np.testing.assert_allclose(powers["p_ech"][mask_ech], 5e5)
    assert (powers["p_ech"][times > 0.2505] == 0.0).all()
    assert (powers["p_ech"][times < 0.1495] == 0.0).all()
    assert (powers["p_helicon"] == 0.0).all()


def test_ida_file_read_in_seconds_with_late_windows_and_hot_cores_dropped(
    tmp_path,
):
    """Slices are sorted and in seconds, the psi_N points repeat per slice, the errors ride along,
    a slice whose fit window ends over the limit after it is dropped,
    one ending at the limit or without a window end is kept,
    and a slice whose Te at the innermost point is over the limit is dropped,
    whatever its outer points read."""
    # The innermost point is last, as nothing in the read assumes an order
    psi_n = np.linspace(1.1, 0.0, 12)
    time_ms = np.array([300.0, 100.0, 200.0, 400.0, 500.0])
    # Window ends [s]: exactly the 30 ms limit past the slice, 35 ms past it, none, and two within it
    time_window_end = np.array([0.330, 0.135, np.nan, 0.410, 0.510])
    te = np.tile(np.linspace(10.0, 2000.0, psi_n.size), (time_ms.size, 1))
    te[0] *= 2.0
    # 400 ms: 25 keV at the innermost point. 500 ms: 25 keV at the outermost point and an ordinary core
    te[3, -1] = 25e3
    te[4, 0] = 25e3
    ida_file = xr.Dataset(
        {
            "T_e": (("time", "psi_n"), te),
            "T_e_err": (("time", "psi_n"), 0.1 * te),
            "n_e": (("time", "psi_n"), np.full(te.shape, 5e19)),
            "n_e_err": (("time", "psi_n"), np.full(te.shape, 2e18)),
            "time_win_end": (("time",), time_window_end),
        },
        coords={"time": time_ms, "psi_n": psi_n},
    )
    path = tmp_path / "IDA_199051_.cdf"
    ida_file.to_netcdf(path)

    ds = ida_dataset(path, 199051, max_lookahead=0.030, max_core_te=20e3)

    np.testing.assert_allclose(ds["time"].values, [0.2, 0.3, 0.5])
    assert ds["ida_psi_n"].dims == ("idx", "ida_point")
    np.testing.assert_allclose(ds["ida_psi_n"].values[1], psi_n)
    np.testing.assert_allclose(ds["ida_t_e"].values[1], te[0])
    np.testing.assert_allclose(ds["ida_t_e_error"].values[1], 0.1 * te[0])
    assert (ds["shot"].values == 199051).all()


def test_ida_quantile_file_read_as_map_with_half_interval_error(tmp_path):
    """A quantile-format file gives its MAP profile, not the median, and the mean of the two quantile distances."""
    psi_n = np.linspace(0.0, 1.1, 12)
    time_ms = np.array([100.0, 200.0])
    shape = (time_ms.size, psi_n.size)
    te_profile = np.linspace(2000.0, 10.0, psi_n.size)
    te_map = np.tile(te_profile, (time_ms.size, 1))
    ne_map = np.full(shape, 5e19)
    ida_file = xr.Dataset(
        {
            "T_e": (("time", "psi_n"), te_map),
            "T_e_med": (("time", "psi_n"), 1.1 * te_map),
            "T_e_err_low": (("time", "psi_n"), 0.1 * te_map),
            "T_e_err_up": (("time", "psi_n"), 0.3 * te_map),
            "n_e": (("time", "psi_n"), ne_map),
            "n_e_med": (("time", "psi_n"), 0.9 * ne_map),
            "n_e_err_low": (("time", "psi_n"), np.full(shape, 1e18)),
            "n_e_err_up": (("time", "psi_n"), np.full(shape, 3e18)),
        },
        coords={"time": time_ms, "psi_n": psi_n},
    )
    path = tmp_path / "IDA_199051_.cdf"
    ida_file.to_netcdf(path)

    ds = ida_dataset(path, 199051, max_lookahead=0.030, max_core_te=20e3)

    np.testing.assert_allclose(ds["ida_t_e"].values, te_map)
    np.testing.assert_allclose(ds["ida_t_e_error"].values, 0.2 * te_map)
    np.testing.assert_allclose(ds["ida_n_e"].values, ne_map)
    np.testing.assert_allclose(ds["ida_n_e_error"].values, 2e18)


# IDA slice times on the grid [s]: the second has a zero ne and a zero Te error at single points,
# the third has no usable reconstruction in reach, the fourth a Te error at the axis of 0.75 Te there,
# and the fifth no usable ne point
IDA_SLICE_TIMES = np.array([0.020, 0.040, 0.060, 0.080, 0.090])
BAD_POINTS_TIME = 0.040
UNMAPPED_TIME = 0.060
LARGE_CORE_ERROR_TIME = 0.080
NO_NE_TIME = 0.090


def _nearest_index(times: np.ndarray, time: float) -> int:
    distances = np.abs(times - time)
    i_nearest = np.argmin(distances)
    return int(i_nearest)


def _unprocessed_shot() -> xr.Dataset:
    """A DIII-D unprocessed shot on a 0.1 s grid: constant q = 2 equilibria and five IDA slices.

    With constant q, Phi_N = psi_N, so each IDA point sits at rho_tor_norm = sqrt(psi_N).
    """
    times = make_uniform_1kHz_timebase(0.1)
    n_t = times.size
    n_psi = 9
    r_grid = np.linspace(1.0, 2.4, 5)
    z_grid = np.linspace(-1.2, 1.2, 7)
    psi_n_points = np.linspace(0.0, 1.1, 23)
    simagx = np.full(n_t, -0.5)
    mask_no_equilibrium = np.abs(times - UNMAPPED_TIME) < 0.003
    simagx[mask_no_equilibrium] = np.nan
    te_rows = np.full((n_t, psi_n_points.size), np.nan)
    te_error_rows = np.full_like(te_rows, np.nan)
    for slice_time in IDA_SLICE_TIMES:
        i_time = _nearest_index(times, slice_time)
        te_rows[i_time] = 2000.0 * (1.0 - 0.8 * psi_n_points)
        te_error_rows[i_time] = 100.0
    i_large_core_error = _nearest_index(times, LARGE_CORE_ERROR_TIME)
    te_error_rows[i_large_core_error, 0] = 1500.0
    ne_rows = np.where(np.isfinite(te_rows), 5e19, np.nan)
    ne_error_rows = np.where(np.isfinite(te_rows), 2e18, np.nan)
    i_no_ne = _nearest_index(times, NO_NE_TIME)
    ne_rows[i_no_ne] = 0.0
    i_bad_points = _nearest_index(times, BAD_POINTS_TIME)
    te_error_rows[i_bad_points, 5] = 0.0
    ne_rows[i_bad_points, -1] = 0.0
    psi_n_rows = np.tile(psi_n_points, (n_t, 1))
    ds = xr.Dataset(
        data_vars={
            "simagx": (("time",), simagx),
            "sibdry": (("time",), np.full(n_t, 0.1)),
            "qpsi": (("time", "psi_idx"), np.full((n_t, n_psi), 2.0)),
            "psirz": (
                ("time", "r_grid", "z_grid"),
                np.zeros((n_t, r_grid.size, z_grid.size)),
            ),
            "ida_psi_n": (("time", "ida_point"), psi_n_rows),
            "ida_t_e": (("time", "ida_point"), te_rows),
            "ida_t_e_error": (("time", "ida_point"), te_error_rows),
            "ida_n_e": (("time", "ida_point"), ne_rows),
            "ida_n_e_error": (("time", "ida_point"), ne_error_rows),
        },
        coords={"time": times, "r_grid": r_grid, "z_grid": z_grid},
    )
    return ds.expand_dims(shot=[199051])


def test_ida_slices_mapped_and_unusable_points_and_slices_dropped(tmp_path):
    """Constant q puts each point at sqrt(psi_N), a slice with no reconstruction in reach stays unmapped,
    a point with a zero value or error is dropped in its variable alone,
    a large Te error at the axis is kept,
    and a slice without a usable ne point is emptied in both variables,
    also in the count the best segment is chosen on."""
    workflow = D3DDataWorkflow(
        ds_name="d3d_test",
        data_assembly_dir=tmp_path,
        shotlist_file=_shotlist(tmp_path),
    )
    ds = _unprocessed_shot()

    fit_input = workflow.prepare_fit_input(199051, ds)

    np.testing.assert_allclose(fit_input.time, IDA_SLICE_TIMES, atol=1e-6)
    psi_n_points = np.linspace(0.0, 1.1, 23)
    np.testing.assert_allclose(fit_input.x[0], np.sqrt(psi_n_points), atol=1e-6)
    assert np.isnan(fit_input.x[2]).all()
    np.testing.assert_allclose(fit_input.te_y[0, 0], 2.0)
    assert np.isfinite(fit_input.ne_y[0]).all()
    assert np.isnan(fit_input.te_y[1, 5])
    assert np.isnan(fit_input.ne_y[1, -1])
    assert np.isfinite(fit_input.ne_y[1, :-1]).all()
    assert np.isfinite(fit_input.te_y[1, 6:]).all()
    np.testing.assert_allclose(fit_input.te_y[3, 0], 2.0)
    np.testing.assert_allclose(fit_input.te_err[3, 0], 1.5)
    assert np.isnan(fit_input.te_y[4]).all()
    assert np.isnan(fit_input.ne_y[4]).all()
    ds_shot = ds.squeeze("shot", drop=True)
    mask_dropped = workflow.prefit_dropped_samples(ds_shot)
    times_dropped = ds_shot["time"].values[mask_dropped]
    np.testing.assert_allclose(times_dropped, [NO_NE_TIME], atol=1e-6)


def _shotlist(tmp_path) -> Path:
    shotlist = tmp_path / "shotlist.txt"
    shotlist.write_text("199051\n")
    return shotlist


def test_only_the_ida_method_serves_diii_d(tmp_path):
    with pytest.raises(ValueError, match="'zk'"):
        D3DDataWorkflow(
            ds_name="d3d_test",
            data_assembly_dir=tmp_path,
            shotlist_file=_shotlist(tmp_path),
            fit_method="zk",
        )


@pytest.mark.slow
@pytest.mark.skipif(
    not IDA_DIR.exists(),
    reason="needs the /fusion IDA databases and DIII-D data server access",
)
def test_live_single_shot(tmp_path):
    """One real shot read from source: physical ranges, the GEQDSK block, and the IDA readings."""
    workflow = D3DDataWorkflow(
        ds_name="d3d_live",
        data_assembly_dir=tmp_path,
        max_num_shots=1,
        fit_method="ida",
    )
    shot = workflow.shotlist[0]

    ds = workflow.get_source_dataset(shot)

    assert ds is not None, f"shot {shot} could not be read, see the log"
    assert "mdsthin" in sys.modules or "MDSplus" in sys.modules
    ip_peak = float(np.abs(ds["current"]).max())
    assert 3e5 < ip_peak < 2.5e6
    assert 1.0 < float(np.abs(ds["bcentr"]).median()) < 2.5
    assert 3e5 < float(np.abs(ds["ip_measured"]).max()) < 2.5e6
    assert 0.5 < float(ds["minor_radius"].median()) < 0.7
    assert 1e19 < float(ds["n_e_line_average"].median()) < 1.5e20
    assert ds.attrs["cocos"] in (1, 3, 5, 7)
    assert np.isfinite(ds["simagx"]).sum() > 1000
    assert ds["ida_t_e"].notnull().any("ida_point").sum() > 10
