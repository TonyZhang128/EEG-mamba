"""A2 artifact masks (docs/01_benchmark/02_splits_preprocessing.md, revised 2026-12-08).

Hard rejection is limited to non-finite samples, flat channels and verifiable
ADC rail clipping in the original EDF.  High amplitude (record p99.99) and the
per-recording median +- 8*MAD rule are quality flags only; they do not remove
windows.  All thresholds are estimated per recording from the A1 signal and
never from labels or another split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .types import Window

HARD_FLAGS = ("flat", "nonfinite", "clipped")


def recording_artifact_stats(a1: np.ndarray) -> dict:
    """Statistics over the whole A1 recording: (C, N) microvolts."""
    med = np.median(a1, axis=1).astype(np.float64)
    mad = np.median(np.abs(a1 - med[:, None]), axis=1).astype(np.float64)
    p9999 = float(np.percentile(np.abs(a1), 99.99))
    return {"median": med, "mad": mad, "abs_p9999": p9999}


def window_reasons(
    x: np.ndarray,
    clipped: np.ndarray,
    stats: dict,
    *,
    use_amp_mad: bool,
    channel_level: bool = False,
    min_valid_channels: int = 1,
    channel_names: list[str] | None = None,
) -> list[dict]:
    """x/clipped: (B, C, T).  Returns one flag dict per window."""
    x = np.asarray(x, dtype=np.float64)
    clipped = np.asarray(clipped, dtype=bool)
    if clipped.shape != x.shape:
        raise ValueError(f"clipped shape {clipped.shape} != signal shape {x.shape}")
    std = x.std(axis=-1)
    flat = np.any(std < 1.0, axis=1)
    nonfinite = ~np.isfinite(x).all(axis=(1, 2))
    clipped_any = np.any(clipped, axis=(1, 2))
    invalid_ch = clipped.any(axis=-1) | (std < 1.0) | ~np.isfinite(x).all(axis=-1)
    valid_channels = x.shape[1] - invalid_ch.sum(axis=1)
    high_amplitude = np.any(np.abs(x) > stats["abs_p9999"], axis=(1, 2))
    if use_amp_mad:
        deviation = np.abs(x - stats["median"][None, :, None])
        amp_mad = np.any(
            (deviation > (8.0 * stats["mad"])[None, :, None]).mean(axis=-1) > 0.01,
            axis=1,
        )
    else:
        amp_mad = np.zeros(x.shape[0], dtype=bool)
    out = []
    names = channel_names or [f"ch{i}" for i in range(x.shape[1])]
    for i in range(x.shape[0]):
        reasons = []
        for name, hit in (("flat", flat[i]), ("nonfinite", nonfinite[i]), ("clipped", clipped_any[i])):
            if hit:
                reasons.append(name)
        masked = [names[c] for c in range(x.shape[1]) if invalid_ch[i, c]]
        valid = bool(valid_channels[i] >= min_valid_channels) if channel_level else not reasons
        out.append(
            {
                "flat": bool(flat[i]),
                "nonfinite": bool(nonfinite[i]),
                "clipped": bool(clipped_any[i]),
                "high_amplitude": bool(high_amplitude[i]),
                "amp_mad": bool(amp_mad[i]),
                "valid_channels": int(valid_channels[i]),
                "invalid_channels": ",".join(masked),
                "valid": valid,
                "reasons": ",".join(reasons),
            }
        )
    return out


def mask_frame(windows: list[Window], reasons: list[dict], arm: str) -> pd.DataFrame:
    if len(windows) != len(reasons):
        raise ValueError("windows and reasons length mismatch")
    rows = []
    for win, reason in zip(windows, reasons):
        row = win.as_row()
        row["arm"] = arm
        row.update(reason)
        rows.append(row)
    return pd.DataFrame(rows)


def all_valid_frame(windows: list[Window], arm: str, n_channels: int = 0) -> pd.DataFrame:
    rows = []
    for win in windows:
        row = win.as_row()
        row.update(
            {
                "arm": arm,
                "flat": False,
                "nonfinite": False,
                "clipped": False,
                "high_amplitude": False,
                "amp_mad": False,
                "valid_channels": n_channels,
                "invalid_channels": "",
                "valid": True,
                "reasons": "",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
