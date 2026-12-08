"""CUCOVID adapter: eyes-closed intervals from events.tsv, subject-level label."""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np

from ..types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window

GROUP_NAMES = {"Covid-19": "covid", "Controls": "control"}


def _read_events(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out = []
    for row in rows:
        try:
            onset = float(row["onset"])
        except (KeyError, ValueError):
            continue
        sample = row.get("sample")
        try:
            sample = int(float(sample)) if sample not in (None, "", "n/a") else None
        except ValueError:
            sample = None
        out.append(
            {
                "onset_s": onset,
                "duration_s": float(row.get("duration") or 0.0),
                "trial_type": str(row.get("trial_type", "")),
                "sample": sample,
            }
        )
    return sorted(out, key=lambda row: row["onset_s"])


def closed_intervals(events: list[dict], edf_duration_s: float, cfg: dict) -> list[tuple[float, float]]:
    closed = cfg["events"]["closed"]
    opened = cfg["events"]["open"]
    gap_events = set(cfg["events"].get("gap_events", []))
    intervals: list[tuple[float, float]] = []
    start: float | None = None
    for row in events:
        t = row["onset_s"]
        kind = row["trial_type"]
        if kind == closed:
            if start is None:
                start = t  # merge consecutive closed events
        elif kind == opened or kind in gap_events:
            if start is not None:
                if t > start:
                    intervals.append((start, t))
                start = None
    if start is not None and edf_duration_s > start:
        intervals.append((start, edf_duration_s))
    return intervals


def _photic_inside(events: list[dict], intervals: list[tuple[float, float]]) -> int:
    count = 0
    for row in events:
        if "photic" not in row["trial_type"].lower() and "fotoestim" not in row["trial_type"].lower():
            continue
        if any(a <= row["onset_s"] <= b for a, b in intervals):
            count += 1
    return count


def _sample_mismatches(events: list[dict], sfreq: float) -> int:
    return sum(
        1
        for row in events
        if row["sample"] is not None and abs(row["onset_s"] * sfreq - row["sample"]) > 1.0
    )


def _estimate_windows(intervals: list[tuple[float, float]], win_s: float, step_s: float) -> int:
    total = 0
    for a, b in intervals:
        if b - a >= win_s:
            total += int(np.floor((b - a - win_s) / step_s)) + 1
    return total


def inventory(cfg: dict) -> Inventory:
    import mne

    root = Path(cfg["root"])
    win_s = float(cfg["window"]["duration_s"])
    step_s = float(cfg["window"]["step_s"])
    units: list[UnitInfo] = []
    recordings: list[RecordingInfo] = []
    exclusions: list[dict] = []
    for group_name, group_label in cfg["groups"].items():
        for sub_dir in sorted((root / group_name).glob("sub-*")):
            subject = sub_dir.name
            edfs = sorted((sub_dir / "eeg").glob("*_eeg.edf"))
            events_paths = sorted((sub_dir / "eeg").glob("*_events.tsv"))
            if not edfs or not events_paths:
                exclusions.append({"recording": subject, "reason": "missing EDF or events.tsv"})
                continue
            raw = mne.io.read_raw_edf(edfs[0], preload=False, verbose="ERROR")
            duration_s = float(raw.n_times / raw.info["sfreq"])
            events = _read_events(events_paths[0])
            intervals = [iv for iv in closed_intervals(events, duration_s, cfg) if iv[1] - iv[0] >= win_s]
            if not intervals:
                exclusions.append({"recording": subject, "reason": "no complete eyes-closed window"})
                continue
            event_counts = dict(collections.Counter(row["trial_type"] for row in events))
            n_windows = _estimate_windows(intervals, win_s, step_s)
            units.append(
                UnitInfo(
                    unit_id=subject,
                    labels={
                        "group": group_name,
                        "group_label": int(group_label),
                        "n_closed_intervals": len(intervals),
                        "n_windows_est": n_windows,
                    },
                    n_recordings=1,
                )
            )
            recordings.append(
                RecordingInfo(
                    recording_id=subject,
                    unit_id=subject,
                    path=edfs[0],
                    meta={
                        "group_name": group_name,
                        "group_label": int(group_label),
                        "closed_intervals": intervals,
                        "event_counts": event_counts,
                        "discontinuity_count": event_counts.get("discontinuity", 0),
                        "photic_inside_closed": _photic_inside(events, intervals),
                        "sample_mismatches": _sample_mismatches(events, float(raw.info["sfreq"])),
                        "edf_duration_s": duration_s,
                    },
                )
            )
    return Inventory(dataset=cfg["name"], units=units, recordings=recordings, exclusions=exclusions)


def _picks(raw, cfg: dict) -> list[int]:
    available = {name.upper(): idx for idx, name in enumerate(raw.ch_names)}
    missing = [ch for ch in cfg["channels"] if ch.upper() not in available]
    if missing:
        raise ValueError(f"missing EEG channels: {missing}")
    return [available[ch.upper()] for ch in cfg["channels"]]


def check_recording(cfg: dict, rec: RecordingInfo) -> str | None:
    import mne

    try:
        raw = mne.io.read_raw_edf(rec.path, preload=False, verbose="ERROR")
        _picks(raw, cfg)
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def load_recording(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    import mne

    raw = mne.io.read_raw_edf(rec.path, preload=True, verbose="ERROR")
    picks = _picks(raw, cfg)
    data = np.asarray(raw.get_data(picks=picks), dtype=np.float32) * 1e6
    meta = {
        "closed_intervals": rec.meta.get("closed_intervals", []),
        "group_name": rec.meta.get("group_name"),
        "group_label": rec.meta.get("group_label"),
        "event_counts": rec.meta.get("event_counts", {}),
        "discontinuity_count": rec.meta.get("discontinuity_count", 0),
        "photic_inside_closed": rec.meta.get("photic_inside_closed", 0),
        "sample_mismatches": rec.meta.get("sample_mismatches", 0),
        "edf_duration_s": rec.meta.get("edf_duration_s"),
    }
    return [
        SegmentData(
            segment_id="0",
            data=data,
            sfreq=float(raw.info["sfreq"]),
            channel_names=tuple(cfg["channels"]),
            meta=meta,
        )
    ]


def build_windows(cfg: dict, rec: RecordingInfo, segments: list[dict]) -> list[Window]:
    seg = segments[0]
    sfreq = int(cfg["sfreq"])
    win = int(round(float(cfg["window"]["duration_s"]) * sfreq))
    step = int(round(float(cfg["window"]["step_s"]) * sfreq))
    n_samples = int(seg["n_samples"])
    label = int(seg["meta"]["group_label"])
    label_name = GROUP_NAMES.get(seg["meta"]["group_name"], str(seg["meta"]["group_name"]))
    windows = []
    for a, b in seg["meta"].get("closed_intervals", []):
        start_s = int(round(float(a) * sfreq))
        end_s = int(round(float(b) * sfreq))
        start = start_s
        while start + win <= min(end_s, n_samples):
            windows.append(
                Window(rec.recording_id, seg["segment_id"], rec.unit_id, start, start + win, label, label_name)
            )
            start += step
    return windows
