"""CHB-MIT adapter: 18 common bipolar leads, summary-derived seizure labels."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.common.preprocess.edf_clipping import edf_rail_mask
from src.common.preprocess.types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window
from src.common.preprocess.windows import chb_label, grid_starts

_SUMMARY_RE = re.compile(r"^(Seizure(?: \d+)? Start Time|Seizure(?: \d+)? End Time):\s*([\d.]+)\s*seconds")
_FILE_RE = re.compile(r"^File Name:\s*(\S+)")


def _parse_summary(path: Path) -> dict[str, list[list[float]]]:
    out: dict[str, list[list[float]]] = {}
    current = None
    start = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _FILE_RE.match(line.strip())
        if m:
            current = m.group(1)
            out[current] = []
            start = None
            continue
        m = _SUMMARY_RE.match(line.strip())
        if m and current is not None:
            value = float(m.group(2))
            if "Start" in m.group(1):
                start = value
            elif start is not None:
                out[current].append([start, value])
                start = None
    return out


def inventory(cfg: dict) -> Inventory:
    root = Path(cfg["root"])
    merge = cfg.get("label_rule", {}).get("unit_merge", {"chb21": "chb01"})
    units: dict[str, dict] = {}
    recordings: list[RecordingInfo] = []
    exclusions: list[dict] = []
    for case_dir in sorted(root.glob("chb[0-9][0-9]")):
        case = case_dir.name
        unit_id = merge.get(case, case)
        summary = case_dir / f"{case}-summary.txt"
        if not summary.exists():
            exclusions.append({"recording": case, "reason": "missing summary"})
            continue
        parsed = _parse_summary(summary)
        unit = units.setdefault(
            unit_id, {"seizures": 0, "seizures_excluded": 0, "n_recordings": 0, "cases": []}
        )
        unit["cases"].append(case)
        excluded_files = cfg.get("exclude_recordings", {})
        for fname, seizures in sorted(parsed.items()):
            path = case_dir / fname
            if not path.exists():
                exclusions.append({"recording": fname, "reason": "summary entry without EDF"})
                continue
            if path.stem in excluded_files:
                exclusions.append(
                    {
                        "recording": path.stem,
                        "reason": excluded_files[path.stem],
                        "affected_seizures": len(seizures),
                    }
                )
                unit["seizures_excluded"] += len(seizures)
                continue
            recordings.append(
                RecordingInfo(
                    recording_id=path.stem,
                    unit_id=unit_id,
                    path=path,
                    session=None,
                    meta={"seizures": seizures, "source_case": case},
                )
            )
            unit["seizures"] += len(seizures)
            unit["n_recordings"] += 1

    ordered = sorted(units.items(), key=lambda kv: (-kv[1]["seizures"], kv[0]))
    n = len(ordered)
    strata = {}
    for rank, (unit_id, _) in enumerate(ordered):
        if rank < n / 3:
            strata[unit_id] = "high"
        elif rank < 2 * n / 3:
            strata[unit_id] = "mid"
        else:
            strata[unit_id] = "low"

    unit_infos = [
        UnitInfo(
            unit_id=unit_id,
            labels={
                "seizures": info["seizures"],
                "seizures_excluded": info["seizures_excluded"],
                "stratum": strata[unit_id],
                "n_recordings": info["n_recordings"],
            },
            n_recordings=info["n_recordings"],
        )
        for unit_id, info in sorted(units.items())
    ]
    audit = {
        "excluded_recordings": [
            row for row in exclusions if "affected_seizures" in row
        ],
        "affected_seizures": sum(row.get("affected_seizures", 0) for row in exclusions),
        "included_seizures": sum(u.labels["seizures"] for u in unit_infos),
    }
    return Inventory(
        dataset=cfg["name"],
        units=unit_infos,
        recordings=recordings,
        exclusions=exclusions,
        audit=audit,
    )


def _normalize(name: str, cfg: dict) -> str | None:
    for prefix in cfg.get("channel_prefix_ignore", []):
        if name.startswith(prefix):
            return None
    return cfg.get("channel_aliases", {}).get(name, name)


def _picks(raw, cfg: dict) -> list[int]:
    available = {}
    for idx, name in enumerate(raw.ch_names):
        normalized = _normalize(name, cfg)
        if normalized is not None:
            available.setdefault(normalized, idx)
    missing = [ch for ch in cfg["channels"] if ch not in available]
    if missing:
        raise ValueError(f"missing {len(missing)} common leads: {missing}")
    return [available[ch] for ch in cfg["channels"]]


def check_recording(cfg: dict, rec: RecordingInfo) -> str | None:
    import mne

    try:
        raw = mne.io.read_raw_edf(rec.path, preload=False, verbose="ERROR")
        _picks(raw, cfg)
    except Exception as exc:  # noqa: BLE001 - report the reason instead of crashing the pilot
        return f"{type(exc).__name__}: {exc}"
    return None


def load_recording(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    import mne

    raw = mne.io.read_raw_edf(rec.path, preload=True, verbose="ERROR")
    picks = _picks(raw, cfg)
    data = np.asarray(raw.get_data(picks=picks), dtype=np.float32) * 1e6
    clipped = edf_rail_mask(raw, picks)
    meta = {
        "seizures": rec.meta.get("seizures", []),
        "source_case": rec.meta.get("source_case"),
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
    gap = int(round(float(cfg["label_rule"]["negative_gap_s"]) * sfreq))
    seizures = [
        (int(round(float(s) * sfreq)), int(round(float(e) * sfreq)))
        for s, e in seg["meta"].get("seizures", [])
    ]
    windows = []
    for start in grid_starts(int(seg["n_samples"]), win, step):
        end = start + win
        labelled = chb_label(start, end, seizures, win_samples=win, negative_gap_samples=gap)
        if labelled is None:
            continue
        label, name = labelled
        windows.append(Window(rec.recording_id, seg["segment_id"], rec.unit_id, start, end, label, name))
    return windows
