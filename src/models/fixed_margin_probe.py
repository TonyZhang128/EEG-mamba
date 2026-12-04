"""A linear probe fit using exact likelihoods of disjoint 4×4 tiles."""

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

_TILE_SIDE = 4
_DIGITS = (_TILE_SIDE + 1) ** np.arange(2 * _TILE_SIDE)


@lru_cache(maxsize=1)
def _tile_support_index():
    cells = _TILE_SIDE**2
    tables = ((np.arange(1 << cells)[:, None] >> np.arange(cells)) & 1).reshape(
        -1, _TILE_SIDE, _TILE_SIDE
    )
    margins = np.column_stack([tables.sum(axis=2), tables.sum(axis=1)]) @ _DIGITS
    order = margins.argsort(kind="stable")
    return tables[order], margins[order]


def _tile_differences(features, labels):
    tables, keys = _tile_support_index()
    key = np.r_[labels.sum(axis=1), labels.sum(axis=0)] @ _DIGITS
    lo, hi = np.searchsorted(keys, key, side="left"), np.searchsorted(keys, key, side="right")
    alternatives = tables[lo:hi] - labels
    return np.einsum("aij,ijk->ak", alternatives, features)


def tile_design(features, labels, rng):
    """Build differences for the complete fiber of each disjoint training tile."""
    if features.shape[:2] != labels.shape or labels.ndim != 2:
        raise ValueError("Training features and labels must share a 2D grid")
    if any(n < _TILE_SIDE or n % _TILE_SIDE for n in labels.shape):
        raise ValueError("Both training axes must be positive multiples of four")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(features).all():
        raise ValueError("Tile training requires finite features and binary labels")
    subjects, videos = [rng.permutation(n).reshape(-1, _TILE_SIDE) for n in labels.shape]
    pieces = [
        _tile_differences(features[s[:, None], v], labels[s[:, None], v])
        for s in subjects
        for v in videos
    ]
    return np.concatenate(pieces), np.array([len(piece) for piece in pieces])


def objective(weights, differences, support_sizes, offsets, factor, ridge):
    logits = differences @ weights
    log_z = np.logaddexp.reduceat(logits, offsets)
    probabilities = np.exp(logits - np.repeat(log_z, support_sizes))
    loss = factor * log_z.sum() + 0.5 * ridge * np.dot(weights, weights)
    gradient = factor * (probabilities @ differences) + ridge * weights
    return float(loss), gradient


def fit_tile_probe(features, labels, rng, ridge):
    design, counts = tile_design(features, labels, rng)
    entropy = np.log(counts).sum()
    if entropy == 0:
        raise ValueError("Every training tile has a singleton support")
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    result = minimize(
        objective,
        np.zeros(features.shape[-1]),
        args=(design, counts, offsets, np.log(2) / entropy, ridge),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "ftol": 1e-11, "gtol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(f"Tile optimization failed: {result.message}")
    return result.x, {
        "informative_tiles": int((counts > 1).sum()),
        "tiles": len(counts),
        "null_entropy": entropy,
        "steps": result.nit,
        "loss": result.fun,
        "weight_norm": float(np.linalg.norm(result.x)),
    }
