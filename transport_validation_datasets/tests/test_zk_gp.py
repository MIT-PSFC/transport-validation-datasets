"""Check that a zk fit reports whether its winning Adam ascent stopped at the iteration cap.

The flag reads a line mkgp prints at the cap and matches the winning ascent by its LML,
both private behavior of the pinned mkgp 3.1.5.
"""

from types import SimpleNamespace

import numpy as np
import pytest

import transport_validation_datasets.gp_fitting.zk.gp as zk_gp
from transport_validation_datasets.gp_fitting.batch_io import FitAnchors, FitBounds

PEDESTAL_RHO = 0.95
X_CHANNELS = np.linspace(0.05, 1.0, 14)
Y_CHANNELS = 1.0 - 0.8 * X_CHANNELS**2
ERR_CHANNELS = np.full(X_CHANNELS.size, 0.03)
X_STAR = np.linspace(0.0, 1.2, 25)
ANCHORS = FitAnchors(
    value=np.array([[1.2, 0.0, 0.01]]),
    grad=np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.1]]),
)


def _fit(monkeypatch, maxiter, tolerance):
    monkeypatch.setattr(zk_gp, "OPTIMIZER_MAXITER", maxiter)
    monkeypatch.setattr(zk_gp, "OPTIMIZER_LML_TOLERANCE", tolerance)
    return zk_gp.fit_profile(
        X_CHANNELS,
        Y_CHANNELS,
        ERR_CHANNELS,
        X_STAR,
        FitBounds(),
        ANCHORS,
        PEDESTAL_RHO,
    )


@pytest.mark.parametrize(
    "maxiter, tolerance, capped",
    [
        # No step changes the LML by this little before the cap
        (50, 1.0e-12, True),
        # Every ascent meets this tolerance long before the cap
        (2000, 1.0e-1, False),
    ],
)
def test_capped_flag_follows_optimizer_stop(monkeypatch, maxiter, tolerance, capped):
    profile = _fit(monkeypatch, maxiter, tolerance)
    assert profile is not None
    assert profile.capped is capped


@pytest.mark.parametrize("capped_winner", [True, False])
def test_capped_flag_taken_from_highest_lml_ascent(capped_winner):
    # mkgp keeps the ascent with the highest LML, a losing ascent says nothing about the fit
    lml_winner = 12.5
    adam_runs = [
        (not capped_winner, 3.0),
        (capped_winner, lml_winner),
        (not capped_winner, 9.0),
    ]
    gp = SimpleNamespace(adam_runs=adam_runs, get_gp_lml=lambda: lml_winner)
    assert zk_gp._winning_ascent_capped(gp) is capped_winner
