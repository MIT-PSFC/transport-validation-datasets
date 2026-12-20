"""Core GP profile fitter of the zk method: monotonic mtanh + shifted log-ratio Student-t GP.

Each slice is fit independently in pure NumPy/SciPy (no mkgp dependency):
1. Normalize by a robust core scale (85th percentile inside rho < 0.7).
2. Fit a smooth, strictly non-negative, even-at-axis monotonic mtanh physical mean
   m(rho) via Cauchy trust-region nonlinear least squares with the rho > 1 value
   and gradient boundary anchors.
3. Fit an even Matern-5/2 Student-t (nu = 4) GP to the shifted log-ratio residual
   r(rho) = log((y + eps) / (m(rho) + eps)) with learned relative jitter sigma_jit,
   MAP hyperparameter optimization (L-BFGS-B), and Gaussian-scale-mixture EM where
   the synthetic boundary anchors remain pinned at full weight lambda = 1.
4. Map posterior mean, derivative, and uncertainties back to physical units via the
   exact delta method, guaranteeing f'(0) = 0 and Var(f'(0)) = 0 identically.

Ships to the cluster with the worker, must adhere to import rules in gp_fitting/__init__.py.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares, minimize

from transport_validation_datasets.gp_fitting.batch_io import FitAnchors, FitBounds
from transport_validation_datasets.gp_fitting.zk.kernel import (
    even_m52_joint_covariance,
    even_m52_predict_blocks,
)

# Columns of the hyps diagnostic arrays in this method's outputs.
HYP_NAMES = (
    "sf",
    "ell",
    "jit",
    "mtanh_b",
    "mtanh_h",
    "mtanh_a1",
    "mtanh_xped",
    "mtanh_w",
)

# Student-t degrees of freedom (heavy-tailed likelihood for smooth outlier downweighting).
STUDENT_T_NU = 4.0

# Shifted log-ratio offset in physical fit units (5 eV for Te, 5e17 m^-3 for ne).
# Allows y -> 0 cleanly at the rho > 1 zero anchors while keeping relative-error scaling inside the LCFS.
LOG_RATIO_EPS = 0.005

# Physical minimum relative error floor (2%), preventing degenerate near-zero error bars
# from hijacking a fit when raw channels are passed directly to the worker.
MIN_REL_ERR_FLOOR = 0.02

# Hyperparameter MAP prior means and standard deviations in log-space for [log_sf, log_ell, log_jit].
_PRIOR_MEAN = np.array([np.log(0.25), np.log(0.55), np.log(0.04)], dtype=float)
_PRIOR_STD = np.array([0.75, 0.45, 0.70], dtype=float)
_SF_BOUNDS = (0.02, 2.0)
_JIT_BOUNDS = (0.01, 0.35)


@dataclass
class ProfileFit:
    """One fitted profile slice, in the data's own fit units.

    Attributes:
        fit: (n_x,) posterior profile on x_star, non-negative.
        std: (n_x,) predictive std, combining latent std and inlier noise in quadrature.
        latent_std: (n_x,) latent std of the fitted profile alone.
        grad: (n_x,) posterior derivative d/drho_tor_norm, 0 where fit is clipped.
        grad_std: (n_x,) latent derivative std, 0 where fit is clipped.
        hyps: Fitted hyperparameter vector ordered by HYP_NAMES.
        weights: (n_data,) final Student-t inlier weights for the Thomson channels.
        n_eff: Effective inlier count sum(min(1, weights)).
        w_rms: Inlier-weighted RMS standardized residual in log-ratio space.
    """

    fit: np.ndarray
    std: np.ndarray
    latent_std: np.ndarray
    grad: np.ndarray
    grad_std: np.ndarray
    hyps: np.ndarray
    weights: np.ndarray
    n_eff: float
    w_rms: float


def _softplus(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable log(1 + exp(z)).

    Args:
        z: Input array.

    Returns:
        Elementwise log(1 + exp(z)).
    """
    return np.logaddexp(0.0, z)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute numerically stable logistic sigmoid 1 / (1 + exp(-z)).

    Args:
        z: Input array.

    Returns:
        Elementwise logistic sigmoid in (0, 1).
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def mtanh_eval(rho: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the smooth, even-at-axis monotonic mtanh physical mean and its derivative.

    Uses rho^2 everywhere so m'(0) = 0 to machine precision, strictly non-negative
    for non-negative (b, h_ped, a1), and smoothly decays from core to SOL floor b.

    Args:
        rho: Radial coordinate array rho_tor_norm.
        params: [b, h_ped, a1, x_ped, w] mean-function parameters.

    Returns:
        Tuple (val, dval_drho) of mean values and first derivatives d/drho_tor_norm.
    """
    b, h_ped, a1, x_ped, w = params
    rho = np.asarray(rho, dtype=float)
    r2 = rho * rho
    xp2 = x_ped * x_ped
    diff = xp2 - r2

    denom = 2.0 * x_ped * w
    sig = _sigmoid(diff / denom)
    dsig_ddiff = sig * (1.0 - sig) / denom

    s_core = 8.0
    arg_sp = s_core * diff
    sp = _softplus(arg_sp) / s_core
    dsp_ddiff = _sigmoid(arg_sp)

    core_amp = h_ped + a1 * sp
    val = b + core_amp * sig
    dval_ddiff = (a1 * dsp_ddiff) * sig + core_amp * dsig_ddiff
    dval_drho = dval_ddiff * (-2.0 * rho)
    return val, dval_drho


def _fit_robust_mtanh_anchored(
    x: np.ndarray,
    y_norm: np.ndarray,
    err_norm: np.ndarray,
    val_anc_norm: np.ndarray,
    grad_anc_norm: np.ndarray,
    pedestal_rho_tor_norm: float = 1.0,
) -> np.ndarray:
    """Fit the 5-parameter monotonic mtanh mean robustly via Cauchy NLS with boundary anchors.

    Args:
        x: (n,) channel rho_tor_norm positions.
        y_norm: (n,) channel values normalized by robust core scale.
        err_norm: (n,) normalized channel errors.
        val_anc_norm: (m_v, 3) normalized value anchor rows [rho, value, error].
        grad_anc_norm: (m_g, 3) normalized gradient anchor rows [rho, grad, error] for rho > 0.
        pedestal_rho_tor_norm: Nominal pedestal/separatrix location used to seed x_ped.

    Returns:
        Fitted [b, h_ped, a1, x_ped, w] parameter array.
    """
    sigma_data = np.hypot(err_norm, 0.05 * y_norm + 0.002)
    xv = val_anc_norm[:, 0] if val_anc_norm.size else np.empty(0)
    yv = val_anc_norm[:, 1] if val_anc_norm.size else np.empty(0)
    ev = np.maximum(val_anc_norm[:, 2], 1e-4) if val_anc_norm.size else np.empty(0)
    xg = grad_anc_norm[:, 0] if grad_anc_norm.size else np.empty(0)
    gg = grad_anc_norm[:, 1] if grad_anc_norm.size else np.empty(0)
    eg = np.maximum(grad_anc_norm[:, 2], 1e-4) if grad_anc_norm.size else np.empty(0)

    def resid(p: np.ndarray) -> np.ndarray:
        m_d, _ = mtanh_eval(x, p)
        parts = [(m_d - y_norm) / sigma_data]
        if xv.size:
            m_v, _ = mtanh_eval(xv, p)
            parts.append((m_v - yv) / ev)
        if xg.size:
            _, dm_g = mtanh_eval(xg, p)
            parts.append((dm_g - gg) / eg)
        return np.concatenate(parts)

    lb = np.array([0.0, 0.0, 0.0, 0.80, 0.015])
    ub = np.array([0.05, 2.5, 4.0, 1.05, 0.35])
    xped_h = float(np.clip(pedestal_rho_tor_norm - 0.05, 0.82, 1.03))
    xped_l = float(np.clip(pedestal_rho_tor_norm - 0.08, 0.82, 1.03))
    starts = (
        np.array([0.002, 0.45, 0.60, xped_h, 0.035]),  # H-mode pedestal
        np.array([0.002, 0.20, 0.90, xped_l, 0.14]),  # L-mode smooth roll-off
    )
    best_p = starts[0]
    best_cost = np.inf
    for p0 in starts:
        try:
            res = least_squares(
                resid,
                p0,
                bounds=(lb, ub),
                loss="cauchy",
                f_scale=2.0,
                ftol=1e-4,
                xtol=1e-4,
                max_nfev=80,
            )
            if np.isfinite(res.cost) and res.cost < best_cost:
                best_cost = float(res.cost)
                best_p = res.x
        except (ValueError, RuntimeError, FloatingPointError):
            continue
    return best_p


def _cholesky_safe(matrix: np.ndarray, jitter: float = 1e-8):
    """Compute a lower Cholesky factorization with escalating diagonal jitter.

    Args:
        matrix: Symmetric positive-definite matrix.
        jitter: Base relative jitter added to the diagonal.

    Returns:
        scipy.linalg.cho_factor tuple, or None if ill-conditioned at all jitter levels.
    """
    n = matrix.shape[0]
    diag_idx = np.diag_indices(n)
    base_scale = max(float(np.mean(np.diag(matrix))), 1e-12)
    for mult in (1.0, 1e2, 1e4, 1e6):
        candidate = matrix.copy()
        candidate[diag_idx] += jitter * mult * base_scale
        try:
            return cho_factor(candidate, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            continue
    return None


def _student_t_em_anchored(
    k_mat: np.ndarray,
    y_all: np.ndarray,
    sigma2_data: np.ndarray,
    sigma2_anc: np.ndarray,
    w_data: np.ndarray,
    nu: float,
    n_iter: int = 10,
):
    """Run Student-t Gaussian-scale-mixture EM with anchor weights pinned at 1.

    Args:
        k_mat: (n_tot, n_tot) joint prior covariance matrix for data and anchors.
        y_all: (n_tot,) residual observations (data channels first, then anchors).
        sigma2_data: (n_data,) base observation variances for the data channels.
        sigma2_anc: (n_anc,) fixed observation variances for the anchors.
        w_data: (n_data,) initial Student-t precision weights.
        nu: Student-t degrees of freedom.
        n_iter: Maximum EM iterations.

    Returns:
        Tuple (weights, c_fac, alpha, f_mean_data, f_var_data), or None if Cholesky fails.
    """
    n_data = sigma2_data.size
    n_tot = y_all.size
    diag_k = np.diag(k_mat)[:n_data]
    w = w_data.copy()
    c_fac = None
    alpha = None
    f_mean_d = np.zeros(n_data)
    f_var_d = diag_k.copy()

    for _ in range(n_iter):
        eff_var = np.concatenate([sigma2_data / np.maximum(w, 1e-6), sigma2_anc])
        a_mat = k_mat.copy()
        a_mat[np.diag_indices(n_tot)] += eff_var
        c_fac = _cholesky_safe(a_mat)
        if c_fac is None:
            return None
        alpha = cho_solve(c_fac, y_all, check_finite=False)
        k_d = k_mat[:n_data, :]
        f_mean_d = k_d @ alpha
        v_d = solve_triangular(c_fac[0], k_d.T, lower=True, check_finite=False)
        f_var_d = np.maximum(0.0, diag_k - np.sum(v_d * v_d, axis=0))

        err2 = (y_all[:n_data] - f_mean_d) ** 2 + f_var_d
        w_new = (nu + 1.0) / (nu + err2 / sigma2_data)
        if np.max(np.abs(w_new - w)) < 2e-3:
            w = w_new
            break
        w = w_new

    eff_var = np.concatenate([sigma2_data / np.maximum(w, 1e-6), sigma2_anc])
    a_mat = k_mat.copy()
    a_mat[np.diag_indices(n_tot)] += eff_var
    c_fac = _cholesky_safe(a_mat)
    if c_fac is None:
        return None
    alpha = cho_solve(c_fac, y_all, check_finite=False)
    k_d = k_mat[:n_data, :]
    f_mean_d = k_d @ alpha
    v_d = solve_triangular(c_fac[0], k_d.T, lower=True, check_finite=False)
    f_var_d = np.maximum(0.0, diag_k - np.sum(v_d * v_d, axis=0))
    return w, c_fac, alpha, f_mean_d, f_var_d


def _robust_core_scale(x: np.ndarray, y: np.ndarray) -> float:
    """Compute a spike-resistant profile normalization scale in fit units.

    Args:
        x: Channel rho_tor_norm positions.
        y: Channel values.

    Returns:
        85th percentile of core channels (rho < 0.7), or of all channels if sparse.
    """
    core_mask = x < 0.7
    if int(core_mask.sum()) >= 3:
        return float(np.percentile(y[core_mask], 85))
    return float(np.percentile(y, 85))


def _outer_grad_anchors(grad_anchors: np.ndarray) -> np.ndarray:
    """Filter gradient anchors to rho > 0 since axis symmetry f'(0) = 0 is exact by construction.

    Args:
        grad_anchors: (n, 3) rows of [rho, grad, error].

    Returns:
        Rows with rho > 0 and positive error.
    """
    arr = np.asarray(grad_anchors, dtype=float)
    if arr.size == 0:
        return np.empty((0, 3), dtype=float)
    keep = (arr[:, 0] > 0.0) & (arr[:, 2] > 0.0)
    return arr[keep]


def fit_profile(
    data_x: np.ndarray,
    data_y: np.ndarray,
    err_y: np.ndarray,
    x_star: np.ndarray,
    fit_bounds: FitBounds,
    anchors: FitAnchors,
    pedestal_rho_tor_norm: float = 1.0,
    nu: float = STUDENT_T_NU,
) -> ProfileFit | None:
    """Fit one profile slice in physical fit units and evaluate on x_star.

    Args:
        data_x: (n,) finite channel rho_tor_norm positions.
        data_y: (n,) positive channel values in fit units (Te [keV] or ne [1e20 m^-3]).
        err_y: (n,) positive channel errors in fit units.
        x_star: (n_x,) target rho_tor_norm grid.
        fit_bounds: Hyperparameter bounds: l1_min and l1_max bound the residual GP length scale.
        anchors: Synthetic value and gradient boundary anchors in fit units.
        pedestal_rho_tor_norm: Nominal pedestal/separatrix location used to seed mtanh x_ped.
        nu: Student-t likelihood degrees of freedom.

    Returns:
        Fitted ProfileFit in the data's own fit units, or None if the fit fails.
    """
    x = np.asarray(data_x, dtype=float)
    y = np.asarray(data_y, dtype=float)
    err = np.maximum(np.asarray(err_y, dtype=float), MIN_REL_ERR_FLOOR * y)
    n = x.size
    if n == 0:
        return None

    scale = _robust_core_scale(x, y)
    if not np.isfinite(scale) or scale < 1e-6:
        return None

    yn = y / scale
    en = err / scale

    val_anc = np.asarray(anchors.value, dtype=float)
    val_anc = val_anc.reshape(-1, 3) if val_anc.size else np.empty((0, 3), dtype=float)
    grad_anc = _outer_grad_anchors(anchors.grad)
    val_anc_n = val_anc * np.array([1.0, 1.0 / scale, 1.0 / scale])
    grad_anc_n = grad_anc * np.array([1.0, 1.0 / scale, 1.0 / scale])

    p_mtanh = _fit_robust_mtanh_anchored(
        x, yn, en, val_anc_n, grad_anc_n, pedestal_rho_tor_norm=pedestal_rho_tor_norm
    )
    m_d, _ = mtanh_eval(x, p_mtanh)

    eps_n = LOG_RATIO_EPS / scale
    r_data = np.log((yn + eps_n) / (m_d + eps_n))
    rel_shift = en / (yn + eps_n)
    sigma2_meas = np.log1p(rel_shift * rel_shift)

    # Transform synthetic rho > 1 value and gradient anchors into shifted log-ratio space
    if val_anc_n.size:
        m_va, _ = mtanh_eval(val_anc_n[:, 0], p_mtanh)
        r_va = np.log((val_anc_n[:, 1] + eps_n) / (m_va + eps_n))
        sig_va = np.minimum(val_anc_n[:, 2] / (val_anc_n[:, 1] + eps_n), 0.5)
        x_val_all = np.concatenate([x, val_anc_n[:, 0]])
    else:
        r_va = np.empty(0, dtype=float)
        sig_va = np.empty(0, dtype=float)
        x_val_all = x

    if grad_anc_n.size:
        m_ga, dm_ga = mtanh_eval(grad_anc_n[:, 0], p_mtanh)
        r_ga = (grad_anc_n[:, 1] - dm_ga) / (m_ga + eps_n)
        sig_ga = np.minimum(grad_anc_n[:, 2] / (m_ga + eps_n), 0.5)
        x_grad_all = grad_anc_n[:, 0]
    else:
        r_ga = np.empty(0, dtype=float)
        sig_ga = np.empty(0, dtype=float)
        x_grad_all = np.empty(0, dtype=float)

    y_all = np.concatenate([r_data, r_va, r_ga])
    sigma2_anc = np.concatenate([sig_va**2, sig_ga**2])

    ell_lo = max(float(fit_bounds.l1_min), 0.05)
    ell_hi = max(float(fit_bounds.l1_max), ell_lo * 1.1)
    bounds = [
        (np.log(_SF_BOUNDS[0]), np.log(_SF_BOUNDS[1])),
        (np.log(ell_lo), np.log(ell_hi)),
        (np.log(_JIT_BOUNDS[0]), np.log(_JIT_BOUNDS[1])),
    ]
    theta = np.clip(
        _PRIOR_MEAN.copy(),
        [b[0] for b in bounds],
        [b[1] for b in bounds],
    )

    def sigma2_data_for(th: np.ndarray) -> np.ndarray:
        jit = np.exp(th[2])
        return sigma2_meas + jit * jit

    def build_k(th: np.ndarray) -> np.ndarray:
        return even_m52_joint_covariance(
            x_val_all, x_grad_all, float(np.exp(2.0 * th[0])), float(np.exp(th[1]))
        )

    em0 = _student_t_em_anchored(
        build_k(theta),
        y_all,
        sigma2_data_for(theta),
        sigma2_anc,
        np.ones(n, dtype=float),
        nu=8.0,
        n_iter=6,
    )
    if em0 is None:
        return None
    weights = em0[0]

    for round_nu in (max(nu, 6.0), nu):
        w_fixed = weights.copy()

        def neg_map_lml(th: np.ndarray) -> float:
            k_mat = build_k(th)
            eff_var = np.concatenate(
                [sigma2_data_for(th) / np.maximum(w_fixed, 1e-6), sigma2_anc]
            )
            a_mat = k_mat.copy()
            a_mat[np.diag_indices(y_all.size)] += eff_var
            c_fac_lml = _cholesky_safe(a_mat)
            if c_fac_lml is None:
                return 1e12
            alpha_lml = cho_solve(c_fac_lml, y_all, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac_lml[0]))))
            nll = 0.5 * (
                float(y_all @ alpha_lml) + logdet + y_all.size * np.log(2.0 * np.pi)
            )
            prior_pen = 0.5 * float(np.sum(((th - _PRIOR_MEAN) / _PRIOR_STD) ** 2))
            return nll + prior_pen

        res = minimize(
            neg_map_lml,
            theta,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 35, "ftol": 1e-4},
        )
        if np.isfinite(res.fun) and res.fun < 1e11 and np.isfinite(res.x).all():
            theta = res.x

        em_res = _student_t_em_anchored(
            build_k(theta),
            y_all,
            sigma2_data_for(theta),
            sigma2_anc,
            weights,
            nu=round_nu,
            n_iter=10,
        )
        if em_res is None:
            return None
        weights, c_fac, alpha, r_mean_d, _ = em_res

    sf = float(np.exp(theta[0]))
    ell = float(np.exp(theta[1]))
    jit = float(np.exp(theta[2]))

    x_out = np.asarray(x_star, dtype=float).ravel()
    m_st, dm_st = mtanh_eval(x_out, p_mtanh)
    k_st, dk_st, k_ss_diag, dk_ss_diag, d2k_ss_diag = even_m52_predict_blocks(
        x_out, x_val_all, x_grad_all, sf * sf, ell
    )

    chol_l = c_fac[0]
    v_mat = solve_triangular(chol_l, k_st.T, lower=True, check_finite=False)
    vp_mat = solve_triangular(chol_l, dk_st.T, lower=True, check_finite=False)

    mu_r = k_st @ alpha
    dmu_r = dk_st @ alpha
    var_r = np.maximum(0.0, k_ss_diag - np.sum(v_mat * v_mat, axis=0))
    var_dr = np.maximum(0.0, d2k_ss_diag - np.sum(vp_mat * vp_mat, axis=0))
    cov_r_dr = dk_ss_diag - np.sum(v_mat * vp_mat, axis=0)

    exp_r = np.exp(np.clip(mu_r, -10.0, 10.0))
    m_plus = m_st + eps_n
    y_unclipped = m_plus * exp_r - eps_n
    fit_norm = np.maximum(y_unclipped, 0.0)
    latent_std_norm = m_plus * exp_r * np.sqrt(var_r)

    # Predictive std combines latent log-variance with inlier-interpolated channel + jitter variance
    inliers = weights > 0.3
    idx_ref = inliers if int(inliers.sum()) >= 3 else np.ones(n, dtype=bool)
    order = np.argsort(x[idx_ref], kind="mergesort")
    s2_ref = sigma2_data_for(theta)[idx_ref][order]
    noise_log_var = np.interp(x_out, x[idx_ref][order], s2_ref)
    pred_std_norm = m_plus * exp_r * np.sqrt(var_r + noise_log_var)

    # Exact derivative of (m + eps) * exp(r) - eps and delta-method variance wrt (r, r')
    grad_unclipped = dm_st * exp_r + m_plus * exp_r * dmu_r
    dg_dr = grad_unclipped
    dg_ddr = m_plus * exp_r
    grad_var_norm = np.maximum(
        0.0,
        (dg_dr**2) * var_r + 2.0 * dg_dr * dg_ddr * cov_r_dr + (dg_ddr**2) * var_dr,
    )
    grad_norm = np.where(y_unclipped > 0.0, grad_unclipped, 0.0)
    grad_std_norm = np.where(y_unclipped > 0.0, np.sqrt(grad_var_norm), 0.0)

    y_fit = fit_norm * scale
    y_pred_std = pred_std_norm * scale
    y_latent_std = latent_std_norm * scale
    y_grad = grad_norm * scale
    y_grad_std = grad_std_norm * scale

    if not all(
        np.isfinite(arr).all()
        for arr in (y_fit, y_pred_std, y_latent_std, y_grad, y_grad_std)
    ):
        return None

    n_eff = float(np.sum(np.minimum(1.0, weights)))
    s2_eff = sigma2_data_for(theta)
    w_rms = float(
        np.sqrt(
            np.sum(weights * ((r_data - r_mean_d) ** 2) / s2_eff)
            / max(float(np.sum(weights)), 1e-9)
        )
    )
    hyps = np.array(
        [
            sf,
            ell,
            jit,
            float(p_mtanh[0]),
            float(p_mtanh[1]),
            float(p_mtanh[2]),
            float(p_mtanh[3]),
            float(p_mtanh[4]),
        ],
        dtype=float,
    )
    return ProfileFit(
        fit=y_fit,
        std=y_pred_std,
        latent_std=y_latent_std,
        grad=y_grad,
        grad_std=y_grad_std,
        hyps=hyps,
        weights=weights,
        n_eff=n_eff,
        w_rms=w_rms,
    )
