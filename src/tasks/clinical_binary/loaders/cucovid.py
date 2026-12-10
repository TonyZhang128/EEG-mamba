"""CUCOVID adapter: stimulation-free eyes-closed resting windows.

The events.tsv vocabulary is richer than the original multi-dataset protocol note: besides
``ojos cerrados``/``ojos abiertos`` and ``discontinuity`` there are
``photic stimulation`` (flashes), ``fotoestimulacion`` (block marker),
``recuperacion`` (recovery marker) and ``LLAMANDO`` (call annotation).
Main-analysis intervals exclude the photic block and its recovery; when the
block end cannot be verified the affected closed segment is dropped.
"""

from __future__ import annotations

import collections
import csv
from pathlib import Path

import numpy as np

from src.common.preprocess.edf_clipping import edf_rail_mask
from src.common.preprocess.types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window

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
    """Closed-eye intervals before photic exclusion, split at discontinuities."""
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


def _photic_blocks(events: list[dict], cfg: dict, edf_duration_s: float) -> list[dict]:
    """Recovery is treated as a start marker and extended to a verifiable end."""
    events_cfg = cfg["events"]
    flashes = sorted(row["onset_s"] for row in events if row["trial_type"] in set(events_cfg["photic"]))
    markers = sorted(
        row["onset_s"] for row in events if row["trial_type"] in set(events_cfg.get("photic_markers", []))
    )
    recoveries = sorted(
        row["onset_s"] for row in events if row["trial_type"] in set(events_cfg.get("recovery", []))
    )
    opens = sorted(row["onset_s"] for row in events if row["trial_type"] == events_cfg["open"])
    gap = float(events_cfg.get("photic_gap_s", 30.0))
    recovery_gap = float(events_cfg.get("recovery_gap_s", 120.0))
    blocks: list[dict] = []

    def block(start: float, recovery: float, n_flashes: int) -> dict:
        later_opens = [value for value in opens if value > recovery]
        end = later_opens[0] if later_opens else float(edf_duration_s)
        return {
            "start": start,
            "end": end,
            "recovery_start": recovery,
            "verifiable": True,
            "isolated": False,
            "n_flashes": n_flashes,
        }

    def isolated(onset: float, n_flashes: int) -> dict:
        return {
            "start": onset,
            "end": onset,
            "recovery_start": None,
            "verifiable": False,
            "isolated": True,
            "n_flashes": n_flashes,
            "reason": "isolated photic marker without a block or recovery",
        }

    groups: list[list[float]] = []
    for onset in flashes:
        if not groups or onset - groups[-1][-1] > gap:
            groups.append([onset])
        else:
            groups[-1].append(onset)
    for group in groups:
        start = group[0]
        nearby = [marker for marker in markers if start - 60.0 <= marker <= group[-1] + 60.0]
        if nearby:
            start = min(start, min(nearby))
        qualifies = len(group) >= 2 or bool(nearby)
        if not qualifies:
            blocks.append(isolated(start, len(group)))
            continue
        recovery = [
            value
            for value in recoveries
            if group[-1] < value <= group[-1] + recovery_gap
        ]
        if recovery:
            blocks.append(block(start, recovery[0], len(group)))
        else:
            blocks.append(
                {
                    "start": start,
                    "end": group[-1],
                    "recovery_start": None,
                    "verifiable": False,
                    "isolated": False,
                    "n_flashes": len(group),
                    "reason": "no recuperacion marker after photic block",
                }
            )
    if not groups:
        for marker in markers:
            recovery = [value for value in recoveries if marker < value <= marker + recovery_gap]
            if recovery:
                blocks.append(block(marker, recovery[0], 0))
            else:
                blocks.append(
                    {
                        "start": marker,
                        "end": marker,
                        "recovery_start": None,
                        "verifiable": False,
                        "isolated": False,
                        "n_flashes": 0,
                        "reason": "photic marker without flashes or recuperacion",
                    }
                )
    return blocks


def _subtract(intervals: list[tuple[float, float]], exclusions: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = list(intervals)
    for x, y in exclusions:
        pieces = []
        for a, b in out:
            if y <= a or x >= b:
                pieces.append((a, b))
                continue
            if a < x:
                pieces.append((a, min(x, b)))
            if b > y:
                pieces.append((max(y, a), b))
        out = pieces
    return [(a, b) for a, b in out if b > a]


def _overlaps(interval: tuple[float, float], block: dict) -> bool:
    return not (block["end"] <= interval[0] or block["start"] >= interval[1])


def rest_intervals(
    closed: list[tuple[float, float]], blocks: list[dict]
) -> tuple[list[tuple[float, float]], list[dict]]:
    """Remove verified photic/recovery blocks; drop segments with unknown boundaries."""
    unverifiable = [
        block for block in blocks if not block["verifiable"] and not block.get("isolated", False)
    ]
    kept = [
        interval
        for interval in closed
        if not any(_overlaps(interval, block) for block in unverifiable)
    ]
    verified = [(block["start"], block["end"]) for block in blocks if block["verifiable"]]
    return _subtract(kept, verified), unverifiable


def _estimate_windows(intervals: list[tuple[float, float]], win_s: float, step_s: float) -> int:
    total = 0
    for a, b in intervals:
        if b - a >= win_s:
            total += int(np.floor((b - a - win_s) / step_s)) + 1
    return total


def _duration(intervals: list[tuple[float, float]]) -> float:
    return round(sum(b - a for a, b in intervals), 3)


def _inside_count(events: list[dict], intervals: list[tuple[float, float]], kinds: set[str]) -> int:
    return sum(
        1
        for row in events
        if row["trial_type"] in kinds and any(a <= row["onset_s"] <= b for a, b in intervals)
    )


def _sample_mismatches(events: list[dict], sfreq: float) -> int:
    return sum(
        1
        for row in events
        if row["sample"] is not None and abs(row["onset_s"] * sfreq - row["sample"]) > 1.0
    )


def inventory(cfg: dict) -> Inventory:
    import mne

    root = Path(cfg["root"])
    win_s = float(cfg["window"]["duration_s"])
    step_s = float(cfg["window"]["step_s"])
    units: list[UnitInfo] = []
    recordings: list[RecordingInfo] = []
    exclusions: list[dict] = []
    audit: dict = {"groups": {}, "aliases": dict(cfg["events"])}

    for group_name, group_label in cfg["groups"].items():
        group_audit = audit["groups"].setdefault(
            group_name,
            {
                "subjects_before": 0,
                "subjects_after": 0,
                "duration_before_s": 0.0,
                "duration_after_s": 0.0,
                "windows_before": 0,
                "windows_after": 0,
                "subjects_with_photic": 0,
                "subjects_unverifiable": 0,
                "subjects_with_other_events": 0,
                "other_events_inside_closed": 0,
                "isolated_photic_events": 0,
                "subjects_with_isolated_photic": 0,
                "subjects_excluded_after": [],
            },
        )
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
            before_all = closed_intervals(events, duration_s, cfg)
            before = [iv for iv in before_all if iv[1] - iv[0] >= win_s]
            blocks = _photic_blocks(events, cfg, duration_s)
            after_all, unverifiable = rest_intervals(before_all, blocks)
            after = [iv for iv in after_all if iv[1] - iv[0] >= win_s]
            event_counts = dict(collections.Counter(row["trial_type"] for row in events))
            llamando = [
                {"onset_s": row["onset_s"], "duration_s": row["duration_s"]}
                for row in events
                if row["trial_type"] in set(cfg["events"].get("other_events", []))
            ]
            if before:
                group_audit["subjects_before"] += 1
                group_audit["duration_before_s"] += _duration(before)
                group_audit["windows_before"] += _estimate_windows(before, win_s, step_s)
            if any(not block.get("isolated", False) for block in blocks):
                group_audit["subjects_with_photic"] += 1
            isolated_blocks = [block for block in blocks if block.get("isolated", False)]
            if isolated_blocks:
                group_audit["isolated_photic_events"] += len(isolated_blocks)
                group_audit["subjects_with_isolated_photic"] += 1
            if unverifiable:
                group_audit["subjects_unverifiable"] += 1
            if not after:
                group_audit["subjects_excluded_after"].append(subject)
                exclusions.append(
                    {
                        "recording": subject,
                        "reason": "no complete stimulation-free eyes-closed window",
                        "windows_before": _estimate_windows(before, win_s, step_s),
                        "duration_before_s": _duration(before),
                    }
                )
                continue
            group_audit["subjects_after"] += 1
            group_audit["duration_after_s"] += _duration(after)
            group_audit["windows_after"] += _estimate_windows(after, win_s, step_s)
            other_inside = _inside_count(
                events, before, set(cfg["events"].get("other_events", []))
            )
            group_audit["other_events_inside_closed"] += other_inside
            if other_inside:
                group_audit["subjects_with_other_events"] += 1
            units.append(
                UnitInfo(
                    unit_id=subject,
                    labels={
                        "group": group_name,
                        "group_label": int(group_label),
                        "n_intervals_before": len(before),
                        "n_intervals_after": len(after),
                        "n_windows_before": _estimate_windows(before, win_s, step_s),
                        "n_windows_after": _estimate_windows(after, win_s, step_s),
                        "duration_before_s": _duration(before),
                        "duration_after_s": _duration(after),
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
                        "closed_intervals_before": before,
                        "rest_intervals": after,
                        "photic_blocks": blocks,
                        "unverifiable_blocks": unverifiable,
                        "event_counts": event_counts,
                        "other_events_inside_closed": other_inside,
                        "llamando_events": llamando,
                        "discontinuity_count": event_counts.get("discontinuity", 0),
                        "sample_mismatches": _sample_mismatches(events, float(raw.info["sfreq"])),
                        "edf_duration_s": duration_s,
                    },
                )
            )
    for group_audit in audit["groups"].values():
        group_audit["duration_before_s"] = round(group_audit["duration_before_s"], 3)
        group_audit["duration_after_s"] = round(group_audit["duration_after_s"], 3)
    return Inventory(
        dataset=cfg["name"],
        units=units,
        recordings=recordings,
        exclusions=exclusions,
        audit=audit,
    )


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
    clipped = edf_rail_mask(raw, picks)
    meta = {
        "rest_intervals": rec.meta.get("rest_intervals", []),
        "closed_intervals_before": rec.meta.get("closed_intervals_before", []),
        "photic_blocks": rec.meta.get("photic_blocks", []),
        "unverifiable_blocks": rec.meta.get("unverifiable_blocks", []),
        "group_name": rec.meta.get("group_name"),
        "group_label": rec.meta.get("group_label"),
        "event_counts": rec.meta.get("event_counts", {}),
        "other_events_inside_closed": rec.meta.get("other_events_inside_closed", 0),
        "llamando_events": rec.meta.get("llamando_events", []),
        "discontinuity_count": rec.meta.get("discontinuity_count", 0),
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
            clipped=clipped,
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
    for a, b in seg["meta"].get("rest_intervals", []):
        start_s = int(round(float(a) * sfreq))
        end_s = int(round(float(b) * sfreq))
        start = start_s
        while start + win <= min(end_s, n_samples):
            windows.append(
                Window(rec.recording_id, seg["segment_id"], rec.unit_id, start, start + win, label, label_name)
            )
            start += step
    return windows
