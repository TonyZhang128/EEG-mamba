"""Trial-local features adapted from LibEER dddff977, data_utils/preprocess.py.

MIT, copyright (c) 2024 xjtu-eeg. See src/third_party/LibEER.LICENSE.
"""

import numpy as np
from scipy import signal


def windows(x: np.ndarray, length: int, stride: int) -> np.ndarray:
    """(channels, samples) -> (windows, channels, length), without copying."""
    return np.lib.stride_tricks.sliding_window_view(x, length, axis=-1)[:, ::stride].swapaxes(0, 1)


def extract_features(
    x: np.ndarray, kind: str, sfreq: int, bands: list, length: int, stride: int
) -> np.ndarray:
    """Return (windows, channels, bands) for one corrected trial."""
    method, _, smoothing = kind.partition("_")
    if method == "de":
        features = []
        for band in bands:
            sos = signal.butter(3, band, btype="bandpass", fs=sfreq, output="sos")
            band_windows = windows(signal.sosfiltfilt(sos, x), length, stride)
            variance = band_windows.var(axis=-1, ddof=1)
            features.append(0.5 * np.log2(2 * np.pi * np.e * np.maximum(variance, 1e-30)))
    elif method == "psd":
        freq, psd = signal.welch(
            windows(x, length, stride), fs=sfreq, nperseg=length, window="hamming"
        )
        power_db = 10 * np.log10(np.maximum(psd, 1e-30))
        features = []
        for low, high in bands:
            bins = (freq >= low) & (freq <= high)
            if not bins.any():
                raise ValueError(f"No PSD bins in [{low}, {high}] Hz at window length {length}")
            features.append(power_db[..., bins].mean(axis=-1))
    else:
        raise ValueError(f"Unknown feature type: {kind}")
    result = np.stack(features, axis=-1)
    if smoothing == "lds":
        result = _lds(result)
    return result.astype(np.float32, copy=False)


def _lds(data: np.ndarray) -> np.ndarray:
    """LibEER's trial-local LDS initialization and Kalman recursion."""
    result = np.empty_like(data)
    gain = 0.01 / 1.01
    variance = (1 - gain) * 0.01
    result[0] = data.mean(axis=0) + gain * (data[0] - 0.01)
    for index in range(1, len(result)):
        prior = variance + 0.0001
        gain = prior / (prior + 1)
        result[index] = result[index - 1] + gain * (data[index] - result[index - 1])
        variance = (1 - gain) * prior
    return result
