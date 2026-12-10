"""B1/B1a features: Welch log band power and Hjorth parameters."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def bandpower(
    x: np.ndarray,
    sfreq: float,
    bands: dict,
    *,
    nperseg: int = 256,
    log_floor: float = 1e-30,
) -> tuple[np.ndarray, list[str]]:
    """x: (B, C, T) -> (B, C, n_bands) log10 mean PSD."""
    b, c, t = x.shape
    nperseg = min(int(nperseg), t)
    freqs, psd = welch(
        x.reshape(b * c, t).astype(np.float64),
        fs=sfreq,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        axis=-1,
    )
    names = []
    values = np.empty((b, c, len(bands)), dtype=np.float64)
    for idx, (name, (low, high)) in enumerate(bands.items()):
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            raise ValueError(f"band {name} has no Welch bins at {sfreq} Hz")
        values[..., idx] = np.log10(np.maximum(psd[:, mask].mean(axis=1), log_floor)).reshape(b, c)
        names.append(name)
    return values.astype(np.float32), names


def hjorth(x: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, list[str]]:
    """x: (B, C, T) -> (B, C, 3) activity/mobility/complexity."""
    var0 = np.var(x, axis=-1, dtype=np.float64)
    dx = np.diff(x, axis=-1)
    var1 = np.var(dx, axis=-1, dtype=np.float64)
    ddx = np.diff(dx, axis=-1)
    var2 = np.var(ddx, axis=-1, dtype=np.float64)
    activity = var0
    mobility = np.sqrt(var1 / np.maximum(var0, eps))
    mobility_dx = np.sqrt(var2 / np.maximum(var1, eps))
    complexity = mobility_dx / np.maximum(mobility, eps)
    return np.stack([activity, mobility, complexity], axis=-1).astype(np.float32), [
        "activity",
        "mobility",
        "complexity",
    ]


def feature_names(channels: list[str], bands: list[str], hjorth_names: list[str]) -> list[str]:
    names = [f"bp_{band}__{ch}" for band in bands for ch in channels]
    names += [f"hjorth_{stat}__{ch}" for stat in hjorth_names for ch in channels]
    return names


def flatten_features(
    bp: np.ndarray,
    hj: np.ndarray | None,
    channels: list[str],
    band_names: list[str],
    hjorth_names: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """(B,C,F) arrays -> (B, C*F), group-major (each band/stat across channels)."""
    parts = []
    names = []
    for idx, band in enumerate(band_names):
        parts.append(bp[:, :, idx])
        names.extend(f"bp_{band}__{ch}" for ch in channels)
    if hj is not None:
        for idx, stat in enumerate(hjorth_names or ["activity", "mobility", "complexity"]):
            parts.append(hj[:, :, idx])
            names.extend(f"hjorth_{stat}__{ch}" for ch in channels)
    return np.concatenate(parts, axis=1), names
