"""Confidence sets by inversion of fixed-mixture likelihood ratios."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp


def log_mean_exp(values, axis=None):
    arr = np.asarray(values)
    count = arr.size if axis is None else arr.shape[axis]
    return logsumexp(arr, axis=axis) - np.log(count)


class DirectionalBlock:
    """A block likelihood when all pieces share one directional coefficient."""

    def __init__(self, pieces, observed, scales):
        self.pieces = pieces
        self.observed = float(observed)
        self.log_sizes = sum(fiber.log_size for fiber, _ in pieces)
        self.log_mixture = float(log_mean_exp(self.log_likelihood_ratio(np.asarray(scales))))

    def log_likelihood_ratio(self, beta):
        beta = np.asarray(beta)
        log_z = sum(f.log_partition(beta[..., None, None] * h) for f, h in self.pieces)
        return beta * self.observed - log_z + self.log_sizes

    def log_e(self, beta):
        return self.log_mixture - self.log_likelihood_ratio(beta)


def confidence_set(log_e, *, alpha=0.025, radius=4.0):
    """Invert a convex log e on a specified domain; flag any truncated endpoints."""
    if not 0 < alpha < 1 or radius <= 0:
        raise ValueError("Invalid confidence level or search radius")
    threshold = -np.log(alpha)
    opt = minimize_scalar(
        log_e, method="bounded", bounds=(-radius, radius), options={"xatol": 2e-5}
    )
    samples = [(opt.x, float(opt.fun)), (-radius, log_e(-radius)), (radius, log_e(radius))]
    middle, value = min(samples, key=lambda item: item[1])
    if value >= threshold:
        return {
            "empty_in_domain": True,
            "minimum_beta": middle,
            "minimum_log_e": value,
            "lo": None,
            "hi": None,
            "lo_truncated": False,
            "hi_truncated": False,
        }

    def barrier(beta):
        return log_e(beta) - threshold

    lower, upper = -radius, radius
    lower_truncated = barrier(lower) <= 0
    upper_truncated = barrier(upper) <= 0
    if not lower_truncated:
        lower = brentq(barrier, lower, middle)
    if not upper_truncated:
        upper = brentq(barrier, middle, upper)
    return {
        "empty_in_domain": False,
        "minimum_beta": middle,
        "minimum_log_e": value,
        "lo": lower,
        "hi": upper,
        "lo_truncated": lower_truncated,
        "hi_truncated": upper_truncated,
    }
