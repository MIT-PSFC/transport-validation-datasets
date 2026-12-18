"""Check the leave-one-out residuals of the zk outlier screen against a direct leave-one-out prediction.

mkgp fits the hyperparameters to the values centered on their mean and divided by their largest deviation,
so the screen has to judge each channel under that same prior.
"""

import numpy as np

from transport_validation_datasets.gp_fitting.zk.cleaning import (
    _loo_standardized_residuals,
)
from transport_validation_datasets.gp_fitting.zk.kernel import build_kernel

PEDESTAL_RHO = 0.95
HYPS = np.array([1.5, 0.5, 0.2, 0.08])  # var, l1, l2, lw
X_CHANNELS = np.linspace(0.05, 1.0, 12)
ERR_CHANNELS = np.full(X_CHANNELS.size, 0.04)
# A profile well above zero with one stray channel, so the prior mean and the scale both matter
Y_CHANNELS = 1.0 - 0.6 * X_CHANNELS**2
Y_CHANNELS[4] += 0.3
VALUE_ANCHORS = np.array([[1.3, 0.0, 0.01], [1.5, 0.0, 0.01]])


def _direct_loo_residuals(x, y, err, value_anchors):
    """Predict each channel from all other points in the units mkgp fits in, one solve per channel"""
    xx = np.concatenate([x, value_anchors[:, 0]])
    yy_raw = np.concatenate([y, value_anchors[:, 1]])
    ee_raw = np.concatenate([err, value_anchors[:, 2]])
    yy_mean = np.mean(yy_raw)
    yy_scale = np.max(np.abs(yy_raw - yy_mean))
    yy = (yy_raw - yy_mean) / yy_scale
    ee = ee_raw / yy_scale
    kernel = build_kernel(PEDESTAL_RHO, HYPS)
    covariance_kernel = kernel(xx, xx, der=0)
    covariance = np.asarray(covariance_kernel, dtype=float)
    residuals = np.empty(x.size)
    for i in range(x.size):
        others = np.arange(xx.size) != i
        covariance_others = covariance[np.ix_(others, others)]
        covariance_others[np.diag_indices_from(covariance_others)] += ee[others] ** 2
        covariance_cross = covariance[i, others]
        weights = np.linalg.solve(covariance_others, covariance_cross)
        mean_predicted = weights @ yy[others]
        variance_latent = covariance[i, i] - covariance_cross @ weights
        variance_predicted = variance_latent + ee[i] ** 2
        residuals[i] = (yy[i] - mean_predicted) / np.sqrt(variance_predicted)
    return residuals


def test_loo_residuals_match_direct_prediction():
    residuals_closed_form = _loo_standardized_residuals(
        X_CHANNELS, Y_CHANNELS, ERR_CHANNELS, VALUE_ANCHORS, PEDESTAL_RHO, HYPS
    )
    residuals_direct = _direct_loo_residuals(
        X_CHANNELS, Y_CHANNELS, ERR_CHANNELS, VALUE_ANCHORS
    )
    np.testing.assert_allclose(residuals_closed_form, residuals_direct, rtol=1e-6)
    assert np.argmax(np.abs(residuals_closed_form)) == 4
