"""A2 conservative artifact masks (EXP-035 / M-010).

All thresholds are estimated per recording from the A1 signal and never from
labels or another split.  A window is rejected when any channel hits any rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .types import Window


def recording_artifact_stats(a1: np.ndarray) -> dict:
    """Statistics over the whole A1 recording: (C, N) microvolts."""
    med = np.median(a1, axis=1).astype(np.float64)
    mad = np.median(np.abs(a1 - med[:, None]), axis=1).astype(np.float64)
    p9999 = float(np.percentile(np.abs(a1), 99.99))
    return {"median": med, "mad": mad, "abs_p9999": p9999}


def window_reasons(
    x: np.ndarray,
    codes: np.ndarray,
    stats: dict,
    *,
    use_amplitude: bool,
) -> list[dict]:
    """x/codes: (B, C, T).  Returns one reason dict per window."""
    x = np.asarray(x, dtype=np.float64)
    codes = np.asarray(codes)
    std = x.std(axis=-1)
    flat = np.any(std < 1.0, axis=1)
    sat = np.any(np.abs(codes.astype(np.int32)) >= 32767, axis=(1, 2)) | np.any(
        np.abs(x) > stats["abs_p9999"], axis=(1, 2)
    )
    nonfinite = ~np.isfinite(x).all(axis=(1, 2))
    if use_amplitude:
        deviation = np.abs(x - stats["median"][None, :, None])
        amp = np.any(
            (deviation > (8.0 * stats["mad"])[None, :, None]).mean(axis=-1) > 0.01,
            axis=1,
        )
    else:
        amp = np.zeros(x.shape[0], dtype=bool)
    out = []
    for i in range(x.shape[0]):
        reasons = []
        if flat[i]:
            reasons.append("flat")
        if sat[i]:
            reasons.append("saturation")
        if nonfinite[i]:
            reasons.append("nonfinite")
        if amp[i]:
            reasons.append("amplitude")
        out.append(
            {
                "flat": bool(flat[i]),
                "saturation": bool(sat[i]),
                "nonfinite": bool(nonfinite[i]),
                "amplitude": bool(amp[i]),
                "valid": not reasons,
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


def all_valid_frame(windows: list[Window], arm: str) -> pd.DataFrame:
    rows = []
    for win in windows:
        row = win.as_row()
        row.update(
            {
                "arm": arm,
                "flat": False,
                "saturation": False,
                "nonfinite": False,
                "amplitude": False,
                "valid": True,
                "reasons": "",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
