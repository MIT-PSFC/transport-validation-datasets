"""Core behavior tests for the zk monotonic mtanh + Student-t log-ratio GP fitter."""

import numpy as np

from transport_validation_datasets.gp_fitting.batch_io import FitAnchors, FitBounds
from transport_validation_datasets.gp_fitting.zk.gp import (
    HYP_NAMES,
    fit_profile,
    mtanh_eval,
)

ANCHORS = FitAnchors(
    value=np.array(
        [
            [1.3, 0.0, 0.01],
            [1.4, 0.0, 0.01],
            [1.5, 0.0, 0.01],
            [1.6, 0.0, 0.01],
        ]
    ),
    grad=np.array(
        [
            [0.0, 0.0, 0.0],
            [1.3, 0.0, 0.1],
            [1.4, 0.0, 0.1],
            [1.5, 0.0, 0.1],
            [1.6, 0.0, 0.1],
        ]
    ),
)


def _pedestal_truth(rho: np.ndarray) -> np.ndarray:
    core = 2.0 * (1.0 - 0.5 * rho**2)
    ped = 0.5 * (1.0 - np.tanh((rho - 0.96) / 0.025))
    return core * ped + 0.015


def test_clean_pedestal_fit_accuracy_derivatives_and_zero_tail():
    x_ch = np.linspace(0.03, 1.06, 30)
    y_ch = _pedestal_truth(x_ch)
    err_ch = np.maximum(0.05 * y_ch, 0.005)
    x_star = np.linspace(0.0, 1.6, 81)
    eps = 1e-5
    x_eval = np.concatenate([x_star, x_star[1:-1] - eps, x_star[1:-1] + eps])

    pf = fit_profile(x_ch, y_ch, err_ch, x_eval, FitBounds(), ANCHORS)

    assert pf is not None
    assert pf.hyps.size == len(HYP_NAMES)
    n = x_star.size
    m = n - 2
    fit0 = pf.fit[:n]
    grad0 = pf.grad[:n]
    grad_std0 = pf.grad_std[:n]

    # Axis symmetry and non-negativity
    assert abs(grad0[0]) < 1e-10
    assert abs(grad_std0[0]) < 1e-10
    assert (fit0 >= 0.0).all()

    # Analytical gradient matches centered finite differences
    fd = (pf.fit[n + m :] - pf.fit[n : n + m]) / (2.0 * eps)
    mask = fit0[1:-1] > 1e-3
    np.testing.assert_allclose(grad0[1:-1][mask], fd[mask], rtol=1e-4, atol=1e-4)

    # Profile tracks the true pedestal inside the LCFS and drives to zero past rho = 1.3
    inside = x_star <= 1.0
    assert (
        np.sqrt(np.mean((fit0[inside] - _pedestal_truth(x_star[inside])) ** 2)) < 0.08
    )
    tail = x_star >= 1.3
    assert np.max(np.abs(fit0[tail])) < 0.02
    assert np.max(np.abs(grad0[tail])) < 0.05


def test_student_t_downweights_large_spike_without_distorting_profile():
    x_ch = np.linspace(0.03, 1.06, 30)
    y_clean = _pedestal_truth(x_ch)
    err_ch = np.maximum(0.05 * y_clean, 0.005)
    y_spike = y_clean.copy()
    y_spike[10] *= 4.0  # massive isolated spike in mid-radius
    x_star = np.linspace(0.0, 1.6, 81)

    pf_clean = fit_profile(x_ch, y_clean, err_ch, x_star, FitBounds(), ANCHORS)
    pf_spike = fit_profile(x_ch, y_spike, err_ch, x_star, FitBounds(), ANCHORS)

    assert pf_clean is not None and pf_spike is not None
    assert pf_spike.weights[10] < 0.2
    inside = x_star <= 1.0
    assert np.max(np.abs(pf_spike.fit[inside] - pf_clean.fit[inside])) < 0.15


def test_mtanh_derivative_and_fit_bounds_and_anchor_edge_cases():
    rho = np.linspace(0.0, 1.5, 31)
    params = np.array([0.01, 0.5, 0.8, 0.95, 0.04])
    m0, dm0 = mtanh_eval(rho, params)
    eps = 1e-6
    m_up, _ = mtanh_eval(rho + eps, params)
    m_dn, _ = mtanh_eval(rho - eps, params)
    assert abs(dm0[0]) < 1e-14
    np.testing.assert_allclose(
        dm0[1:], (m_up[1:] - m_dn[1:]) / (2.0 * eps), rtol=1e-5, atol=1e-6
    )
    assert np.all(np.diff(m0) <= 1e-12)

    # FitBounds clamp ell, predictive std >= latent std, and zero-error value anchors do not crash
    x_ch = np.linspace(0.03, 1.04, 24)
    y_ch = _pedestal_truth(x_ch)
    err_ch = np.maximum(0.05 * y_ch, 0.005)
    x_star = np.linspace(0.0, 1.5, 31)
    bounds = FitBounds(l1_min=0.45, l1_max=0.65)
    zero_err_anchors = FitAnchors(
        value=np.array([[1.3, 0.0, 0.0]]),
        grad=np.empty((0, 3)),
    )
    pf = fit_profile(x_ch, y_ch, err_ch, x_star, bounds, zero_err_anchors)
    assert pf is not None
    assert 0.45 - 1e-6 <= pf.hyps[1] <= 0.65 + 1e-6
    assert (pf.std >= pf.latent_std - 1e-12).all()
    assert (
        fit_profile(np.empty(0), np.empty(0), np.empty(0), x_star, bounds, ANCHORS)
        is None
    )
