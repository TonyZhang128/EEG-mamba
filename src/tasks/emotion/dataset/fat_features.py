"""DEAP feature extraction matching the released FAT preprocessing.

FAT (YanhaoHuang23/FAT) extracts differential entropy on overlapping 2 s
windows with a 1 s stride, applies an RTS-smoothed Kalman filter to every
channel/band series, and uses five non-standard bands. This module reproduces
those choices exactly; it is deliberately separate from the LibEER-style
feature pipeline in :mod:`src.tasks.emotion.dataset.deap_features`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy import signal

if TYPE_CHECKING:
    from src.tasks.emotion.dataset.deap import DEAPCache

FAT_BANDS_HZ = ((4, 7), (8, 10), (8, 13), (14, 29), (30, 45))
FAT_WINDOW_SECONDS = 2.0
FAT_STRIDE_SECONDS = 1.0


def rts_smooth(
    values: np.ndarray,
    transition_covariance: float = 0.01,
    observation_covariance: float = 1.0,
    initial_covariance: float = 1.0,
) -> np.ndarray:
    """Rauch-Tung-Striebel smoother for pykalman's random-walk model.

    The released code calls ``pykalman.KalmanFilter(transition_matrices=1,
    observation_matrices=1, initial_state_mean=values[0],
    initial_state_covariance=1, observation_covariance=1,
    transition_covariance=0.01).smooth(values)``.
    """
    values = np.asarray(values, dtype=np.float64)
    length = len(values)
    filtered = np.empty(length)
    filtered_cov = np.empty(length)
    predicted = np.empty(length)
    predicted_cov = np.empty(length)
    mean = values[0]
    covariance = initial_covariance
    for step, observation in enumerate(values):
        if step:
            covariance += transition_covariance
        predicted[step] = mean
        predicted_cov[step] = covariance
        gain = covariance / (covariance + observation_covariance)
        mean += gain * (observation - mean)
        covariance *= 1 - gain
        filtered[step] = mean
        filtered_cov[step] = covariance
    smoothed = filtered.copy()
    for step in range(length - 2, -1, -1):
        gain = filtered_cov[step] / predicted_cov[step + 1]
        smoothed[step] = filtered[step] + gain * (
            smoothed[step + 1] - predicted[step + 1]
        )
    return smoothed


def windows(x: np.ndarray, length: int, stride: int) -> np.ndarray:
    """(channels, samples) -> (channels, windows, length) without copying."""
    return np.lib.stride_tricks.sliding_window_view(x, length, axis=-1)[:, ::stride]


def extract_trial_features(
    trial: np.ndarray,
    *,
    sfreq: int = 128,
    window_seconds: float = FAT_WINDOW_SECONDS,
    stride_seconds: float = FAT_STRIDE_SECONDS,
    bands: tuple[tuple[float, float], ...] = FAT_BANDS_HZ,
) -> np.ndarray:
    """Return (windows, channels, bands) for one raw DEAP trial."""
    length = round(window_seconds * sfreq)
    stride = round(stride_seconds * sfreq)
    stimulus = trial[:, 3 * sfreq :]
    segments = windows(stimulus, length, stride)
    features = np.empty((segments.shape[0], segments.shape[1], len(bands)), dtype=np.float32)
    for band_index, (low, high) in enumerate(bands):
        coefficients = signal.butter(4, [low, high], btype="bandpass", fs=sfreq)
        filtered = signal.filtfilt(*coefficients, segments, axis=-1)
        variance = filtered.var(axis=-1, ddof=1)
        features[..., band_index] = 0.5 * np.log(2 * np.pi * np.e * np.maximum(variance, 1e-30))
    smoothed = np.empty_like(features)
    for channel in range(features.shape[0]):
        for band in range(features.shape[2]):
            smoothed[channel, :, band] = rts_smooth(features[channel, :, band])
    return smoothed.transpose(1, 0, 2)


def build_cache(
    cache: DEAPCache,
    output_dir: Path,
    *,
    sfreq: int = 128,
    window_seconds: float = FAT_WINDOW_SECONDS,
    stride_seconds: float = FAT_STRIDE_SECONDS,
    bands: tuple[tuple[float, float], ...] = FAT_BANDS_HZ,
) -> Path:
    """Compute and persist FAT features for every subject/trial.

    Output shape is ``(subjects, trials, windows, channels, bands)``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    n_subjects, n_trials = cache.x.shape[:2]
    rows = []
    for subject in range(n_subjects):
        for trial in range(n_trials):
            rows.append(extract_trial_features(cache.x[subject, trial], sfreq=sfreq,
                                               window_seconds=window_seconds,
                                               stride_seconds=stride_seconds,
                                               bands=bands))
        print(f"FAT features: subject {subject + 1}/{n_subjects}", flush=True)
    features = np.stack([np.stack(rows[i * n_trials : (i + 1) * n_trials])
                         for i in range(n_subjects)])
    path = output_dir / "features.npy"
    np.save(path, features.astype(np.float32))
    meta = {
        "shape": list(features.shape),
        "sfreq": sfreq,
        "window_seconds": window_seconds,
        "stride_seconds": stride_seconds,
        "bands_hz": [list(band) for band in bands],
        "baseline_discarded_seconds": 3,
        "differential_entropy": "0.5 * ln(2*pi*e*var(ddof=1)) on per-window filtfilt",
        "smoothing": "pykalman-compatible RTS smoother, Q=0.01, R=1, P0=1",
        "subject_ids": list(cache.subject_ids),
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return path


def load_cache(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")
