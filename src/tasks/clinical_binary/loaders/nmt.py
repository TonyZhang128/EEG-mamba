"""NMT adapter: BIDS copy of Zenodo 10909103 with recording-level labels.

Labels come from ``Labels.csv`` (``recordname`` -> normal/abnormal).  Each
``recordname`` is matched one-to-one with a BIDS sidecar's
``OriginalFilename``; the BIDS ``sub-*`` directory is the subject unit and
owns exactly one recording.  Gate G1 is documented in
``docs/03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_g1_audit.json``.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.common.preprocess.edf_clipping import edf_rail_mask
from src.common.preprocess.types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window
from src.common.preprocess.windows import grid_starts


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_label_rows(cfg: dict) -> dict[str, dict]:
    """Read Labels.csv and return ``recordname -> row``; reject duplicates."""
    path = Path(cfg["labels_csv"])
    expected = cfg.get("labels_sha256")
    digest = _sha256(path)
    if expected and digest != expected:
        raise ValueError(f"{path}: SHA-256 {digest} does not match labels_sha256 {expected}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels: dict[str, dict] = {}
    duplicates = []
    for row in rows:
        name = str(row.get("recordname", "")).strip()
        label = str(row.get("label", "")).strip().lower()
        if not name or label not in set(cfg["labels"].values()):
            continue
        if name in labels:
            duplicates.append(name)
        labels[name] = {
            "recordname": name,
            "label": label,
            "age": str(row.get("age", "")).strip(),
            "gender": str(row.get("gender", "")).strip(),
            "source_split": str(row.get("loc", "")).strip(),
        }
    if duplicates:
        raise ValueError(f"{path}: duplicate recordnames {sorted(set(duplicates))[:10]}")
    if not labels:
        raise ValueError(f"{path}: no usable label rows")
    return labels


def _read_sidecar(sub_dir: str) -> dict:
    subject = Path(sub_dir).name
    sidecars = sorted(Path(sub_dir).glob("eeg/*_eeg.json"))
    edfs = sorted(Path(sub_dir).glob("eeg/*_eeg.edf"))
    row = {"subject": subject, "n_sidecars": len(sidecars), "n_edfs": len(edfs)}
    if len(sidecars) != 1 or len(edfs) != 1:
        row["error"] = f"expected 1 EDF and 1 sidecar, found {len(edfs)} / {len(sidecars)}"
        return row
    try:
        sidecar = json.loads(sidecars[0].read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report, do not abort the inventory
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row["edf"] = edfs[0]
    row["original_filename"] = str(sidecar.get("OriginalFilename", "")).strip()
    row["sampling_frequency"] = sidecar.get("SamplingFrequency")
    row["recording_duration"] = sidecar.get("RecordingDuration")
    row["eeg_channel_count"] = sidecar.get("EEGChannelCount")
    if not row["original_filename"]:
        row["error"] = "missing OriginalFilename"
    return row


def _scan_sidecars(cfg: dict) -> list[dict]:
    sub_dirs = sorted(str(path) for path in Path(cfg["root"]).glob("sub-*"))
    workers = int(cfg.get("inventory_workers", 16))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_read_sidecar, sub_dirs))


def inventory(cfg: dict) -> Inventory:
    labels = load_label_rows(cfg)
    sidecars = _scan_sidecars(cfg)
    by_original: dict[str, list[dict]] = {}
    exclusions: list[dict] = []
    for row in sidecars:
        if "error" in row:
            exclusions.append({"recording": row["subject"], "reason": row["error"]})
            continue
        by_original.setdefault(row["original_filename"], []).append(row)

    duplicates = {name: [row["subject"] for row in rows] for name, rows in by_original.items() if len(rows) > 1}
    if duplicates:
        raise ValueError(f"NMT: duplicate OriginalFilename in BIDS sidecars: {duplicates}")

    units: list[UnitInfo] = []
    recordings: list[RecordingInfo] = []
    unmatched_labels = sorted(set(labels) - set(by_original))
    label_index = {name: int(code) for code, name in cfg["labels"].items()}
    for original, rows in sorted(by_original.items(), key=lambda kv: kv[1][0]["subject"]):
        row = rows[0]
        subject = row["subject"]
        meta = labels.get(original)
        if meta is None:
            exclusions.append({"recording": subject, "reason": f"no label for {original}"})
            continue
        units.append(
            UnitInfo(
                unit_id=subject,
                labels={"label": meta["label"]},
                n_recordings=1,
            )
        )
        recordings.append(
            RecordingInfo(
                recording_id=subject,
                unit_id=subject,
                path=row["edf"],
                meta={
                    "original_filename": original,
                    "label": meta["label"],
                    "label_index": label_index[meta["label"]],
                    "age": meta["age"],
                    "gender": meta["gender"],
                    "source_split": meta["source_split"],
                    "sidecar_sampling_frequency": row["sampling_frequency"],
                    "sidecar_recording_duration": row["recording_duration"],
                    "sidecar_eeg_channels": row["eeg_channel_count"],
                },
            )
        )

    counts: dict[str, int] = {}
    for unit in units:
        counts[unit.labels["label"]] = counts.get(unit.labels["label"], 0) + 1
    audit = {
        "labels_csv": str(Path(cfg["labels_csv"])),
        "labels_sha256": _sha256(Path(cfg["labels_csv"])),
        "labels_sha256_expected": cfg.get("labels_sha256"),
        "n_label_rows": len(labels),
        "n_bids_subjects": len(sidecars),
        "n_matched": len(units),
        "match_rate": round(len(units) / max(len(set(labels) | set(by_original)), 1), 6),
        "label_counts": dict(sorted(counts.items())),
        "unmatched_labels": unmatched_labels,
        "duplicate_original_filenames": duplicates,
        "subjects_with_label": len(units),
        "max_recordings_per_subject": max((u.n_recordings for u in units), default=0),
    }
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
    except Exception as exc:  # noqa: BLE001 - report the reason instead of crashing the pilot
        return f"{type(exc).__name__}: {exc}"
    return None


def load_recording(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    import mne

    raw = mne.io.read_raw_edf(rec.path, preload=True, verbose="ERROR")
    picks = _picks(raw, cfg)
    unit_scale = float(cfg.get("unit_scale", 1.0))
    data = np.asarray(raw.get_data(picks=picks), dtype=np.float32) * 1e6 * unit_scale
    use_edf_rails = bool(cfg.get("artifacts", {}).get("use_edf_rails", True))
    clipped = edf_rail_mask(raw, picks) if use_edf_rails else np.zeros_like(data, dtype=bool)
    meta = {
        "original_filename": rec.meta.get("original_filename"),
        "label": rec.meta.get("label"),
        "label_index": rec.meta.get("label_index"),
        "source_split": rec.meta.get("source_split"),
        "unit_scale": unit_scale,
        "use_edf_rails": use_edf_rails,
        "native_sfreq": float(raw.info["sfreq"]),
        "native_duration_s": float(raw.n_times / raw.info["sfreq"]),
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
    label = int(rec.meta["label_index"])
    label_name = str(rec.meta["label"])
    windows = []
    for start in grid_starts(int(seg["n_samples"]), win, step):
        windows.append(
            Window(rec.recording_id, seg["segment_id"], rec.unit_id, start, start + win, label, label_name)
        )
    return windows
