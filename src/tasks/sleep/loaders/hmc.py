"""HMC adapter: 4 EEG leads, 30 s epochs from _sleepscoring.edf annotations."""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from src.common.preprocess.edf_clipping import edf_rail_mask
from src.common.preprocess.types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window


def _paths(cfg: dict, subject: str) -> tuple[Path, Path]:
    root = Path(cfg["root"])
    return root / f"{subject}.edf", root / f"{subject}_sleepscoring.edf"


def _stage_annotations(cfg: dict, subject: str) -> list[dict]:
    import mne

    _, scoring = _paths(cfg, subject)
    annotations = mne.read_annotations(scoring)
    description_to_label = {v: k for k, v in cfg["labels"].items()}
    out = []
    for onset, duration, description in zip(
        annotations.onset, annotations.duration, annotations.description
    ):
        label = description_to_label.get(str(description))
        if label is None:
            continue
        out.append(
            {
                "onset_s": float(onset),
                "duration_s": float(duration),
                "label": label,
                "description": str(description),
            }
        )
    return out


def _txt_annotations(cfg: dict, subject: str) -> list[dict]:
    _, scoring = _paths(cfg, subject)
    txt = scoring.with_suffix(".txt")
    if not txt.exists():
        return []
    description_to_label = {v: k for k, v in cfg["labels"].items()}
    out = []
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 5:
            continue
        label = description_to_label.get(fields[4])
        if label is None:
            continue
        try:
            onset = float(fields[2])
            duration = float(fields[3])
        except ValueError:
            continue
        out.append({"onset_s": onset, "duration_s": duration, "label": label})
    return out


def _crosscheck(edf: list[dict], txt: list[dict]) -> dict:
    edf_keys = collections.Counter((row["label"], round(row["onset_s"], 2)) for row in edf)
    txt_keys = collections.Counter((row["label"], round(row["onset_s"], 2)) for row in txt)
    missing = edf_keys - txt_keys
    extra = txt_keys - edf_keys
    return {
        "n_edf": len(edf),
        "n_txt": len(txt),
        "n_matched": sum((edf_keys & txt_keys).values()),
        "n_missing_in_txt": sum(missing.values()),
        "n_extra_in_txt": sum(extra.values()),
        "missing_examples": [list(k) for k, _ in list(missing.items())[:5]],
        "extra_examples": [list(k) for k, _ in list(extra.items())[:5]],
    }


def inventory(cfg: dict) -> Inventory:
    root = Path(cfg["root"])
    units: list[UnitInfo] = []
    recordings: list[RecordingInfo] = []
    exclusions: list[dict] = []
    for scoring in sorted(root.glob("SN*_sleepscoring.edf")):
        subject = scoring.name.split("_")[0]
        main, _ = _paths(cfg, subject)
        if not main.exists():
            exclusions.append({"recording": subject, "reason": "missing main EDF"})
            continue
        edf_annotations = _stage_annotations(cfg, subject)
        if not edf_annotations:
            exclusions.append({"recording": subject, "reason": "no stage annotations"})
            continue
        counts = collections.Counter(row["label"] for row in edf_annotations)
        dominant = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        crosscheck = _crosscheck(edf_annotations, _txt_annotations(cfg, subject))
        labels = {"dominant_stage": dominant, "n_epochs": len(edf_annotations)}
        labels.update({f"stage_{key}": value for key, value in counts.items()})
        units.append(UnitInfo(unit_id=subject, labels=labels, n_recordings=1))
        recordings.append(
            RecordingInfo(
                recording_id=subject,
                unit_id=subject,
                path=main,
                meta={
                    "scoring_path": str(scoring),
                    "stage_annotations": edf_annotations,
                    "crosscheck": crosscheck,
                },
            )
        )
    audit = {
        "crosscheck_totals": {
            key: sum(rec.meta["crosscheck"].get(key, 0) for rec in recordings)
            for key in ("n_edf", "n_txt", "n_matched", "n_missing_in_txt", "n_extra_in_txt")
        },
        "n_subjects": len(units),
    }
    return Inventory(
        dataset=cfg["name"], units=units, recordings=recordings, exclusions=exclusions, audit=audit
    )


def check_recording(cfg: dict, rec: RecordingInfo) -> str | None:
    import mne

    try:
        raw = mne.io.read_raw_edf(rec.path, preload=False, verbose="ERROR")
        missing = [ch for ch in cfg["channels"] if ch not in raw.ch_names]
        if missing:
            return f"missing channels: {missing}"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def load_recording(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    import mne

    raw = mne.io.read_raw_edf(rec.path, preload=True, verbose="ERROR")
    missing = [ch for ch in cfg["channels"] if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"{rec.recording_id}: missing channels {missing}")
    picks = [raw.ch_names.index(ch) for ch in cfg["channels"]]
    data = np.asarray(raw.get_data(picks=picks), dtype=np.float32) * 1e6
    clipped = edf_rail_mask(raw, picks)
    meta = {
        "stage_annotations": rec.meta["stage_annotations"],
        "crosscheck": rec.meta.get("crosscheck", {}),
        "main_duration_s": float(raw.n_times / raw.info["sfreq"]),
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
    label_index = {label: idx for idx, label in enumerate(cfg["labels"])}
    n_samples = int(seg["n_samples"])
    windows = []
    for row in seg["meta"].get("stage_annotations", []):
        start = int(round(float(row["onset_s"]) * sfreq))
        duration = float(row["duration_s"])
        if duration <= 0:
            duration = float(cfg["window"]["duration_s"])
        end = start + int(round(duration * sfreq))
        if start < 0 or end > n_samples or end <= start:
            continue
        label = row["label"]
        windows.append(
            Window(
                rec.recording_id,
                seg["segment_id"],
                rec.unit_id,
                start,
                end,
                label_index[label],
                label.upper() if label != "R" else "R",
            )
        )
    return windows
