"""Tests for the disruption-py helpers: the errors kept from a retrieval and the zero of an absent power record."""

import numpy as np
import pytest
from disruption_py.core.physics_method.params import PhysicsMethodParams
from disruption_py.inout.mds import mdsExceptions
from disruption_py.machine.tokamak import Tokamak

from transport_validation_datasets.dispy_utils import (
    _register_verbose_level,
    injected_power,
    keep_retrieval_errors,
    retrieval_failure_reason,
)

# A shot number no other test keeps errors under
SHOT = 900001


class _Params:
    shot_id = SHOT


@keep_retrieval_errors
def _read_node(error, params):
    raise error


@keep_retrieval_errors
def _method_reading_node(error, params):
    return _read_node(error, params)


def test_kept_errors_named_once_and_lost_connection_raised():
    """An absent record fails the shot with its reason, named by the innermost hook only,
    the errors are cleared once taken, and a dropped socket raises OSError so the shot is retried."""
    retrieval_failure_reason(SHOT)
    error_absent = mdsExceptions.TreeNODATA()
    params = _Params()
    with pytest.raises(mdsExceptions.TreeNODATA):
        _method_reading_node(error_absent, params)

    reason = retrieval_failure_reason(SHOT)

    assert reason.startswith("_read_node raised TreeNODATA")
    assert "_method_reading_node" not in reason
    assert retrieval_failure_reason(SHOT) is None

    error_dropped = BrokenPipeError("Connection closed by peer")
    with pytest.raises(BrokenPipeError):
        _read_node(error_dropped, params)
    with pytest.raises(OSError, match="lost the data server"):
        retrieval_failure_reason(SHOT)


class _StubPowerConnection:
    """Raises the given error for every read."""

    def __init__(self, error):
        self.error = error

    def get_data_with_dims(self, path, tree_name=None):
        raise self.error


def _power(error) -> np.ndarray:
    _register_verbose_level()
    connection = _StubPowerConnection(error)
    times = np.linspace(0.0, 1.0, 5)
    params = PhysicsMethodParams(
        shot_id=SHOT,
        tokamak=Tokamak.D3D,
        disruption_time=None,
        mds_conn=connection,
        times=times,
    )
    return injected_power(params, r"\top.nb:pinj", "d3d")


def test_injected_power_zero_only_for_absent_record():
    """A missing node or tree reads as a system that did not run, a server error is raised, never read as zero."""
    assert (_power(mdsExceptions.TreeNNF()) == 0.0).all()
    assert (_power(mdsExceptions.TreeFOPENR()) == 0.0).all()
    with pytest.raises(mdsExceptions.MDSplusERROR):
        _power(mdsExceptions.MDSplusERROR())
