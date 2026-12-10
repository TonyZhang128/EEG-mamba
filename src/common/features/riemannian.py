"""B3: per-window covariance plus fold-fitted Riemannian tangent mapping."""

from __future__ import annotations

import numpy as np


def covariance_vectors(x: np.ndarray, *, assume_centered: bool = False) -> np.ndarray:
    """x: (B, C, T) -> (B, C*(C+1)/2) Ledoit-Wolf covariance upper triangle."""
    from sklearn.covariance import ledoit_wolf

    b, c, _ = x.shape
    rows = []
    for idx in range(b):
        cov, _ = ledoit_wolf(x[idx].T, assume_centered=assume_centered)
        tri = np.triu_indices(c)
        rows.append(cov[tri])
    return np.asarray(rows, dtype=np.float32)


def covariance_names(channels: list[str]) -> list[str]:
    names = []
    for i, a in enumerate(channels):
        for b in range(i, len(channels)):
            names.append(f"cov_{a}__{channels[b]}")
    return names


def vectors_to_covariances(vectors: np.ndarray) -> np.ndarray:
    """Inverse of the upper-triangle vectorisation used by ``covariance_vectors``."""
    vectors = np.asarray(vectors)
    n_features = vectors.shape[1]
    n_channels = int((np.sqrt(8 * n_features + 1) - 1) / 2)
    if n_channels * (n_channels + 1) // 2 != n_features:
        raise ValueError(f"{n_features} features are not an upper-triangle vector")
    rows, cols = np.triu_indices(n_channels)
    out = np.zeros((vectors.shape[0], n_channels, n_channels), dtype=vectors.dtype)
    out[:, rows, cols] = vectors
    out[:, cols, rows] = vectors
    return out


def fit_tangent(covariances: np.ndarray, metric: str = "riemann"):
    """Fit tangent-space reference on training-fold covariances only.

    Accepts either (n, C, C) matrices or upper-triangle vectors.
    """
    from pyriemann.tangentspace import TangentSpace

    matrices = np.asarray(covariances)
    if matrices.ndim == 2:
        matrices = vectors_to_covariances(matrices)
    model = TangentSpace(metric=metric)
    model.fit(matrices)
    return model


def transform_tangent(model, covariances: np.ndarray) -> np.ndarray:
    matrices = np.asarray(covariances)
    if matrices.ndim == 2:
        matrices = vectors_to_covariances(matrices)
    return model.transform(matrices)


def riemann_mean(covariances: np.ndarray, metric: str = "riemann") -> np.ndarray:
    from pyriemann.utils.mean import mean_covariance

    matrices = np.asarray(covariances)
    if matrices.ndim == 2:
        matrices = vectors_to_covariances(matrices)
    return mean_covariance(matrices, metric=metric)
