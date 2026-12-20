"""Analytic derivative and symmetry tests for the zk even Matern-5/2 kernel."""

import numpy as np

from transport_validation_datasets.gp_fitting.zk.kernel import (
    even_m52_joint_covariance,
    even_m52_predict_blocks,
)

SF2 = 1.3
ELL = 0.45
X1 = np.linspace(0.0, 1.4, 9)
X2 = np.linspace(0.05, 1.5, 7)
STEP = 1e-6


def test_joint_covariance_is_symmetric_and_psd():
    k_mat = even_m52_joint_covariance(X2, np.array([1.3, 1.5]), SF2, ELL)
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(k_mat)
    assert eigvals.min() >= -1e-12


def test_exact_axis_symmetry_at_rho_zero():
    k_st, dk_st, k_ss, dk_ss, d2k_ss = even_m52_predict_blocks(
        np.array([0.0, 0.5]), X2, np.array([1.3, 1.5]), SF2, ELL
    )
    assert np.allclose(dk_st[0], 0.0, atol=1e-14)
    assert abs(dk_ss[0]) < 1e-14
    assert abs(d2k_ss[0]) < 1e-14
    assert k_ss[0] > 0.0
    assert d2k_ss[1] > 0.0


def test_input_derivatives_match_central_differences():
    x_grad = np.array([1.3, 1.5])
    _, dk_st, _, dk_ss, d2k_ss = even_m52_predict_blocks(X1, X2, x_grad, SF2, ELL)
    k_up, _, _, _, _ = even_m52_predict_blocks(X1 + STEP, X2, x_grad, SF2, ELL)
    k_dn, _, _, _, _ = even_m52_predict_blocks(X1 - STEP, X2, x_grad, SF2, ELL)
    fd_dk = (k_up - k_dn) / (2.0 * STEP)
    np.testing.assert_allclose(dk_st, fd_dk, rtol=1e-5, atol=1e-6)

    # Check K_gv and K_gg blocks in joint covariance against finite differences
    x_v = X2
    k_joint = even_m52_joint_covariance(x_v, x_grad, SF2, ELL)
    n_v = x_v.size
    k_gv = k_joint[n_v:, :n_v]
    k_gg = k_joint[n_v:, n_v:]
    ku, _, _, _, _ = even_m52_predict_blocks(x_grad + STEP, x_v, np.empty(0), SF2, ELL)
    kd, _, _, _, _ = even_m52_predict_blocks(x_grad - STEP, x_v, np.empty(0), SF2, ELL)
    np.testing.assert_allclose(k_gv, (ku - kd) / (2.0 * STEP), rtol=1e-5, atol=1e-6)

    _, dku, _, _, _ = even_m52_predict_blocks(
        x_grad, x_grad + STEP, np.empty(0), SF2, ELL
    )
    _, dkd, _, _, _ = even_m52_predict_blocks(
        x_grad, x_grad - STEP, np.empty(0), SF2, ELL
    )
    np.testing.assert_allclose(k_gg, (dku - dkd) / (2.0 * STEP), rtol=1e-5, atol=1e-6)

    # Check diagonal of dK/dx and d^2K/dxdy at interior x > 0
    x_int = np.array([0.4, 0.9, 1.3])
    _, _, _, dk_diag, d2_diag = even_m52_predict_blocks(
        x_int, x_v, np.empty(0), SF2, ELL
    )
    for idx, x0 in enumerate(x_int):
        k_u, dk_u, _, _, _ = even_m52_predict_blocks(
            np.array([x0]), np.array([x0 + STEP]), np.empty(0), SF2, ELL
        )
        k_d, dk_d, _, _, _ = even_m52_predict_blocks(
            np.array([x0]), np.array([x0 - STEP]), np.empty(0), SF2, ELL
        )
        np.testing.assert_allclose(
            dk_diag[idx],
            float((k_u[0, 0] - k_d[0, 0]) / (2.0 * STEP)),
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            d2_diag[idx],
            float((dk_u[0, 0] - dk_d[0, 0]) / (2.0 * STEP)),
            rtol=1e-5,
            atol=1e-6,
        )
