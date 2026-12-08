"""Deterministic preprocessing arms A1/A3 (no fitted parameters)."""

from __future__ import annotations

import numpy as np


def build_a1(x: np.ndarray, sfreq: float, notch_hz: float) -> np.ndarray:
    """0.5-45 Hz zero-phase FIR band-pass followed by a power-line notch."""
    import mne

    y = mne.filter.filter_data(
        np.asarray(x, dtype=np.float64),
        sfreq=sfreq,
        l_freq=0.5,
        h_freq=45.0,
        method="fir",
        phase="zero",
        pad="reflect_limited",
        verbose=False,
    )
    y = mne.filter.notch_filter(
        y,
        Fs=sfreq,
        freqs=[float(notch_hz)],
        method="fir",
        phase="zero",
        pad="reflect_limited",
        verbose=False,
    )
    return np.ascontiguousarray(y, dtype=np.float32)


def zscore_windows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-window, per-channel z-score.  x: (..., C, T)."""
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float64)
    std = x.std(axis=-1, keepdims=True, dtype=np.float64)
    std = np.maximum(std, eps)
    out = (x.astype(np.float64) - mean) / std
    return np.ascontiguousarray(out, dtype=np.float32)
