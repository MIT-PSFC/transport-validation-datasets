"""Even Matern-5/2 kernel with exact value and derivative covariance blocks.

Symmetrizing the stationary Matern-5/2 kernel across rho = 0,

    K(x, y) = 0.5 * sf^2 * [k0((x - y) / ell) + k0((x + y) / ell)],

guarantees positive definiteness, C^2 sample paths (smooth profiles with continuous
first derivatives), and exact axis symmetry f'(0) = 0 with Var(f'(0)) = 0 without
a singular derivative observation at the magnetic axis.

Ships to the cluster with the worker, must adhere to import rules in gp_fitting/__init__.py.
"""

import numpy as np

SQRT5 = float(np.sqrt(5.0))


def _m52_0(d: np.ndarray) -> np.ndarray:
    """Evaluate unit-scale Matern-5/2 kernel k0(d).

    Args:
        d: Scaled coordinate difference.

    Returns:
        Kernel value k0(d).
    """
    s = SQRT5 * np.abs(d)
    return (1.0 + s + (s * s) / 3.0) * np.exp(-s)


def _m52_1(d: np.ndarray) -> np.ndarray:
    """Evaluate first derivative d/dd of the unit-scale Matern-5/2 kernel.

    Args:
        d: Scaled coordinate difference.

    Returns:
        First derivative k0'(d).
    """
    s = SQRT5 * np.abs(d)
    return -(5.0 / 3.0) * d * (1.0 + s) * np.exp(-s)


def _m52_2(d: np.ndarray) -> np.ndarray:
    """Evaluate second derivative d^2/dd^2 of the unit-scale Matern-5/2 kernel.

    Args:
        d: Scaled coordinate difference.

    Returns:
        Second derivative k0''(d).
    """
    s = SQRT5 * np.abs(d)
    return (5.0 / 3.0) * (s * s - s - 1.0) * np.exp(-s)


def even_m52_joint_covariance(
    x_val: np.ndarray, x_grad: np.ndarray, sf2: float, ell: float
) -> np.ndarray:
    """Build the joint covariance matrix for value and gradient observations.

    Args:
        x_val: (n_v,) radial positions of value observations.
        x_grad: (n_g,) radial positions of first-derivative observations.
        sf2: Squared kernel amplitude.
        ell: Kernel length scale in rho_tor_norm.

    Returns:
        (n_v + n_g, n_v + n_g) symmetric positive-semidefinite covariance matrix.
    """
    inv_l = 1.0 / ell
    uv = np.asarray(x_val, dtype=float) * inv_l
    ug = np.asarray(x_grad, dtype=float) * inv_l

    dm_vv = uv[:, None] - uv[None, :]
    dp_vv = uv[:, None] + uv[None, :]
    k_vv = 0.5 * sf2 * (_m52_0(dm_vv) + _m52_0(dp_vv))
    if ug.size == 0:
        return k_vv

    dm_gv = ug[:, None] - uv[None, :]
    dp_gv = ug[:, None] + uv[None, :]
    k_gv = 0.5 * sf2 * inv_l * (_m52_1(dm_gv) + _m52_1(dp_gv))

    dm_gg = ug[:, None] - ug[None, :]
    dp_gg = ug[:, None] + ug[None, :]
    k_gg = 0.5 * sf2 * (inv_l * inv_l) * (-_m52_2(dm_gg) + _m52_2(dp_gg))
    return np.block([[k_vv, k_gv.T], [k_gv, k_gg]])


def even_m52_predict_blocks(
    x_star: np.ndarray,
    x_val: np.ndarray,
    x_grad: np.ndarray,
    sf2: float,
    ell: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build prediction cross-covariances and prior diagonals on x_star.

    Args:
        x_star: (n_s,) evaluation radial grid.
        x_val: (n_v,) training value observation positions.
        x_grad: (n_g,) training gradient observation positions.
        sf2: Squared kernel amplitude.
        ell: Kernel length scale in rho_tor_norm.

    Returns:
        Tuple (k_star, dk_star, k_ss_diag, dk_ss_diag, d2k_ss_diag):
        cross-covariance for values (n_s, n_v + n_g),
        cross-covariance for derivatives (n_s, n_v + n_g),
        prior value variance diagonal (n_s,),
        prior value-derivative cross-covariance diagonal (n_s,),
        and prior derivative variance diagonal (n_s,).
    """
    inv_l = 1.0 / ell
    us = np.asarray(x_star, dtype=float) * inv_l
    uv = np.asarray(x_val, dtype=float) * inv_l
    ug = np.asarray(x_grad, dtype=float) * inv_l

    dm_sv = us[:, None] - uv[None, :]
    dp_sv = us[:, None] + uv[None, :]
    k_sv = 0.5 * sf2 * (_m52_0(dm_sv) + _m52_0(dp_sv))
    dk_sv = 0.5 * sf2 * inv_l * (_m52_1(dm_sv) + _m52_1(dp_sv))

    if ug.size > 0:
        dm_sg = us[:, None] - ug[None, :]
        dp_sg = us[:, None] + ug[None, :]
        k_sg = 0.5 * sf2 * inv_l * (-_m52_1(dm_sg) + _m52_1(dp_sg))
        dk_sg = 0.5 * sf2 * (inv_l * inv_l) * (-_m52_2(dm_sg) + _m52_2(dp_sg))
        k_star = np.hstack([k_sv, k_sg])
        dk_star = np.hstack([dk_sv, dk_sg])
    else:
        k_star = k_sv
        dk_star = dk_sv

    two_us = 2.0 * us
    k_ss_diag = 0.5 * sf2 * (1.0 + _m52_0(two_us))
    dk_ss_diag = 0.5 * sf2 * inv_l * _m52_1(two_us)
    d2k_ss_diag = 0.5 * sf2 * (inv_l * inv_l) * ((5.0 / 3.0) + _m52_2(two_us))
    return k_star, dk_star, k_ss_diag, dk_ss_diag, d2k_ss_diag
