#!/usr/bin/env python
"""BP-002 coverage checks before formal training."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.common.preprocess.arms import build_a1
from src.common.preprocess.config import (
    dataset_config,
    load_config,
    preprocessed_dir,
    run_dir,
    with_overrides,
    write_json,
)
from src.common.preprocess.pipeline import _start_peak_monitor, _write_source_snapshot
from src.common.preprocess.splits import build_split, split_hash, write_split
from src.common.preprocess.store import resample_clipped, resample_segment
from src.registry import get_adapter


def _hard_flags(x: np.ndarray, clipped: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    clipped = np.asarray(clipped, dtype=bool)
    flat = np.any(x.std(axis=-1) < 1.0, axis=1)
    nonfinite = ~np.isfinite(x).all(axis=(1, 2))
    clipped_any = np.any(clipped, axis=(1, 2))
    valid = ~(flat | nonfinite | clipped_any)
    return valid, flat, nonfinite, clipped_any


def _window_batches(windows, batch_size=256):
    for start in range(0, len(windows), batch_size):
        yield windows[start : start + batch_size]


def _save_run(cfg, run_id, payload, metadata_name):
    path = run_dir(cfg, run_id)
    path.mkdir(parents=True)
    (path / "logs").mkdir()
    write_json(path / "effective_config.json", cfg)
    write_json(path / "metadata" / metadata_name, payload)
    payload["source_snapshot"] = _write_source_snapshot(path)
    write_json(path / "run.json", payload)
    (path / "logs" / "pilot.log").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_chbmit(
    subjects: set[str] | None = None,
    run_id: str | None = None,
    seizure_only: bool = False,
    channel_level: bool = False,
    min_valid_channels: int = 9,
) -> dict:
    cfg = load_config("configs/seizure/chbmit.yaml")
    adapter = get_adapter("chbmit")
    run_id = run_id or "20261208-chbmit-full-coverage"
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists() or run_dir(cfg, run_id).exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    stop, peak = _start_peak_monitor()
    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    write_split(data_path / "splits" / "fold-0.json", split)

    selected = [
        rec
        for rec in inventory.recordings
        if (subjects is None or rec.unit_id in subjects)
        and (not seizure_only or len(rec.meta.get("seizures", [])) > 0)
    ]
    records = []
    window_rows: list[dict] = []
    for index, rec in enumerate(selected, start=1):
        segments = adapter.load_recording(cfg, rec)
        seg = segments[0]
        x = resample_segment(seg, int(cfg["sfreq"]))
        clipped = resample_clipped(seg.clipped, seg.sfreq, int(cfg["sfreq"]), x.shape[1])
        a1 = build_a1(x, int(cfg["sfreq"]), float(cfg["notch_hz"]))
        windows = adapter.build_windows(
            cfg, rec, [{"segment_id": "0", "n_samples": x.shape[1], "meta": seg.meta}]
        )
        counts = {"candidate": 0, "valid": 0, "seizure_candidate": 0, "seizure_valid": 0,
                  "non_seizure_candidate": 0, "non_seizure_valid": 0, "flat": 0, "clipped": 0, "valid_channel_sum": 0}
        for batch in _window_batches(windows):
            xb = np.stack([a1[:, w.start : w.end] for w in batch])
            cb = np.stack([clipped[:, w.start : w.end] for w in batch])
            valid, flat, _, clipped_any = _hard_flags(xb, cb)
            if channel_level:
                invalid_ch = (
                    cb.any(axis=-1)
                    | (xb.std(axis=-1) < 1.0)
                    | ~np.isfinite(xb).all(axis=-1)
                )
                valid_ch = xb.shape[1] - invalid_ch.sum(axis=1)
                valid = valid_ch >= min_valid_channels
            else:
                valid_ch = np.full(len(batch), xb.shape[1], dtype=int)
            counts["candidate"] += len(batch)
            counts["valid"] += int(valid.sum())
            counts["flat"] += int(flat.sum())
            counts["clipped"] += int(clipped_any.sum())
            for win, ok, n_ch in zip(batch, valid, valid_ch):
                if win.label == 1:
                    counts["seizure_candidate"] += 1
                    counts["seizure_valid"] += int(ok)
                    counts["valid_channel_sum"] += int(n_ch)
                    window_rows.append(
                        {
                            "recording_id": rec.recording_id,
                            "subject_id": rec.unit_id,
                            "start": win.start,
                            "end": win.end,
                            "valid": bool(ok),
                            "valid_channels": int(n_ch),
                        }
                    )
                else:
                    counts["non_seizure_candidate"] += 1
                    counts["non_seizure_valid"] += int(ok)
        records.append({"recording_id": rec.recording_id, "subject_id": rec.unit_id, **counts})
        if index % 50 == 0:
            print(f"[chbmit] {index}/{len(selected)}", flush=True)

    frame = pd.DataFrame(records)
    by_patient = (
        frame.groupby("subject_id")[["seizure_candidate", "seizure_valid", "non_seizure_candidate", "non_seizure_valid", "valid_channel_sum"]]
        .sum()
        .reset_index()
    )
    by_patient["avg_valid_channels"] = by_patient["valid_channel_sum"] / by_patient["seizure_candidate"].replace(0, np.nan)
    by_patient["seizure_retention"] = by_patient["seizure_valid"] / by_patient["seizure_candidate"].replace(0, np.nan)
    by_patient["pass"] = (by_patient["seizure_valid"] >= 5) & (by_patient["seizure_retention"] >= 0.5)
    stop.set()
    payload = {
        "dataset": "chbmit",
        "run_id": run_id,
        "protocol": "BP-002 v1.0",
        "split_sha256": split_hash(split),
        "n_patients": len(by_patient),
        "n_recordings": len(frame),
        "excluded_recordings": inventory.audit.get("excluded_recordings", []),
        "affected_seizures": inventory.audit.get("affected_seizures", 0),
        "a2_policy": "channel_level" if channel_level else "window_level",
        "min_valid_channels": min_valid_channels if channel_level else None,
        "by_patient": by_patient.to_dict(orient="records"),
        "by_recording": records,
        "gate": {
            "threshold": "each patient >=5 A3 seizure windows and retention >=0.5",
            "passed": bool(by_patient["pass"].all()),
            "failed_patients": by_patient.loc[~by_patient["pass"], "subject_id"].tolist(),
        },
        "peak_memory_mb": round(peak[0] / (1024.0 * 1024.0), 1),
    }
    (data_path / "metadata").mkdir()
    write_json(data_path / "effective_config.json", cfg)
    pd.DataFrame(window_rows).to_parquet(
        data_path / "metadata" / "chbmit_seizure_windows.parquet", compression="zstd", index=False
    )
    _save_run(cfg, run_id, payload, "chbmit_full_coverage.json")
    return payload


def check_hmc_test(run_id: str | None = None) -> dict:
    cfg = with_overrides(load_config("configs/sleep/hmc.yaml"), store_id="hmc-test-coverage-v1")
    channel_level = cfg.get("artifacts", {}).get("clipping_policy") == "channel_level"
    min_valid_channels = int(cfg.get("artifacts", {}).get("min_valid_channels", 1))
    adapter = get_adapter("hmc")
    run_id = run_id or "20261208-hmc-test-coverage"
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists() or run_dir(cfg, run_id).exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    stop, peak = _start_peak_monitor()
    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    write_split(data_path / "splits" / "fold-0.json", split)
    recordings = [rec for rec in inventory.recordings if rec.unit_id in set(split["test"])]
    records = []
    for index, rec in enumerate(recordings, start=1):
        segments = adapter.load_recording(cfg, rec)
        seg = segments[0]
        x = resample_segment(seg, int(cfg["sfreq"]))
        clipped = resample_clipped(seg.clipped, seg.sfreq, int(cfg["sfreq"]), x.shape[1])
        a1 = build_a1(x, int(cfg["sfreq"]), float(cfg["notch_hz"]))
        windows = adapter.build_windows(
            cfg, rec, [{"segment_id": "0", "n_samples": x.shape[1], "meta": seg.meta}]
        )
        counts = {"candidate": 0, "valid": 0, "flat": 0, "clipped": 0}
        per_stage = {}
        for batch in _window_batches(windows):
            xb = np.stack([a1[:, w.start : w.end] for w in batch])
            cb = np.stack([clipped[:, w.start : w.end] for w in batch])
            valid, flat, _, clipped_any = _hard_flags(xb, cb)
            if channel_level:
                invalid_ch = (
                    cb.any(axis=-1)
                    | (xb.std(axis=-1) < 1.0)
                    | ~np.isfinite(xb).all(axis=-1)
                )
                valid_ch = xb.shape[1] - invalid_ch.sum(axis=1)
                valid = valid_ch >= min_valid_channels
            else:
                valid_ch = np.full(len(batch), xb.shape[1], dtype=int)
            counts["candidate"] += len(batch)
            counts["valid"] += int(valid.sum())
            counts["flat"] += int(flat.sum())
            counts["clipped"] += int(clipped_any.sum())
            for win, ok in zip(batch, valid):
                row = per_stage.setdefault(win.label_name, {"candidate": 0, "valid": 0})
                row["candidate"] += 1
                row["valid"] += int(ok)
        records.append({"recording_id": rec.recording_id, "subject_id": rec.unit_id, **counts})
        for stage, row in per_stage.items():
            records[-1][f"{stage}_candidate"] = row["candidate"]
            records[-1][f"{stage}_valid"] = row["valid"]
        if index % 5 == 0:
            print(f"[hmc-test] {index}/{len(recordings)}", flush=True)

    frame = pd.DataFrame(records).fillna(0)
    stages = list(cfg["labels"])
    totals = {stage: {"candidate": int(frame.get(f"{stage}_candidate", 0).sum()),
                      "valid": int(frame.get(f"{stage}_valid", 0).sum())} for stage in stages}
    for stage in stages:
        totals[stage]["pass"] = totals[stage]["valid"] >= 100
    stop.set()
    payload = {
        "dataset": "hmc",
        "run_id": run_id,
        "protocol": "BP-002 v1.0",
        "split_sha256": split_hash(split),
        "n_test_subjects": len(recordings),
        "test_subjects": sorted(split["test"]),
        "by_subject": frame.to_dict(orient="records"),
        "test_stage_totals": totals,
        "gate": {
            "threshold": "test fold each stage >=100 A2-valid epochs",
            "passed": all(stage["pass"] for stage in totals.values()),
            "failed_stages": [stage for stage, row in totals.items() if not row["pass"]],
        },
        "peak_memory_mb": round(peak[0] / (1024.0 * 1024.0), 1),
    }
    _save_run(cfg, run_id, payload, "hmc_test_coverage.json")
    return payload


def check_bci(dataset: str, run_id: str | None = None) -> dict:
    cfg = load_config(dataset_config(dataset))
    adapter = get_adapter(dataset)
    inventory = adapter.inventory(cfg)
    rows = []
    for unit in inventory.units:
        classes = {name: int(unit.labels.get(f"class_{name}", 0)) for name in cfg["labels"].values()}
        rows.append(
            {
                "subject_id": unit.unit_id,
                "n_trials": int(unit.labels.get("n_trials", 0)),
                **{f"class_{name}": value for name, value in classes.items()},
                "pass": all(value >= 10 for value in classes.values()),
            }
        )
    frame = pd.DataFrame(rows)
    run_id = run_id or f"20261208-{dataset}-loso-coverage"
    payload = {
        "dataset": dataset,
        "run_id": run_id,
        "protocol": "BP-002 v1.0",
        "n_subjects": len(frame),
        "by_subject": rows,
        "gate": {
            "threshold": "each LOSO subject each class >=10 trials",
            "passed": bool(frame["pass"].all()),
            "failed_subjects": frame.loc[~frame["pass"], "subject_id"].tolist(),
        },
    }
    _save_run(cfg, run_id, payload, f"{dataset}_loso_coverage.json")
    return payload


def check_nmt(run_id: str | None = None) -> dict:
    """NMT coverage under BP-002 v1.3: label/subject counts per split.

    The NMT gate is defined on independent subjects, so this check uses the
    frozen split and BIDS sidecar metadata (duration, channel count) without
    reading every waveform. Per-recording channel names are enforced by the
    loader's check_recording during full preprocessing.
    """
    run_id = run_id or "20261208-nmt-coverage"
    cfg = load_config("configs/clinical_binary/nmt.yaml")
    adapter = get_adapter("nmt")
    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    split_digest = split_hash(split)
    pilot_split_sha256 = "5e3d0ee7b0ce6665e227d6038f7a87cda40c349a7201e274dbf0708d0cde85d8"
    win_s = float(cfg["window"]["duration_s"])

    label_by_unit = {unit.unit_id: unit.labels["label"] for unit in inventory.units}
    meta_by_unit = {rec.unit_id: rec.meta for rec in inventory.recordings}

    thresholds = {"train": 100, "val": 50, "test": 50}
    coverage: dict = {}
    by_unit = []
    failures = []
    for split_name in ("train", "val", "test"):
        coverage[split_name] = {}
        for unit_id in split[split_name]:
            label = label_by_unit[unit_id]
            meta = meta_by_unit[unit_id]
            duration = meta.get("sidecar_recording_duration")
            channels = meta.get("sidecar_eeg_channels")
            can_window = duration is not None and float(duration) >= win_s
            by_unit.append(
                {
                    "subject_id": unit_id,
                    "split": split_name,
                    "label": label,
                    "sidecar_duration_s": duration,
                    "sidecar_eeg_channels": channels,
                    "can_window": bool(can_window),
                }
            )
            entry = coverage[split_name].setdefault(
                label, {"subjects": 0, "with_duration_ge_window": 0, "with_21_eeg_channels": 0}
            )
            entry["subjects"] += 1
            entry["with_duration_ge_window"] += int(can_window)
            entry["with_21_eeg_channels"] += int(channels == 21)
        for label, entry in coverage[split_name].items():
            threshold = thresholds[split_name]
            if entry["subjects"] < threshold or entry["with_duration_ge_window"] < threshold:
                failures.append(
                    {
                        "split": split_name,
                        "label": label,
                        "threshold": threshold,
                        "subjects": entry["subjects"],
                        "with_duration_ge_window": entry["with_duration_ge_window"],
                    }
                )
        if set(coverage[split_name]) != {"normal", "abnormal"}:
            failures.append({"split": split_name, "reason": "missing a class"})
    if split_digest != pilot_split_sha256:
        failures.append(
            {
                "reason": "split SHA-256 differs from the frozen pilot split",
                "expected": pilot_split_sha256,
                "actual": split_digest,
            }
        )

    payload = {
        "dataset": "nmt",
        "run_id": run_id,
        "protocol": "BP-002 v1.3",
        "split_sha256": split_digest,
        "pilot_split_sha256": pilot_split_sha256,
        "n_units": len(inventory.units),
        "window_duration_s": win_s,
        "coverage": coverage,
        "by_unit": by_unit,
        "inventory_audit": inventory.audit,
        "gate": {
            "threshold": "train each label >=100 subjects; val/test each label >=50 subjects; every split has both labels; duration >= window",
            "passed": not failures,
            "failures": failures,
        },
        "notes": "Channel names are checked per recording by the loader during full preprocessing; this gate uses sidecar metadata.",
    }
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    _save_run(cfg, run_id, payload, "nmt_coverage.json")
    write_split(data_path / "splits" / "fold-0.json", split)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["chbmit", "hmc", "bci2a", "bci2b", "nmt"])
    parser.add_argument("--subjects", default=None, help="comma-separated CHB patient IDs")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--seizure-only", action="store_true")
    parser.add_argument("--channel-level", action="store_true")
    parser.add_argument("--min-valid-channels", type=int, default=9)
    args = parser.parse_args()
    if args.dataset == "chbmit":
        subjects = set(args.subjects.split(",")) if args.subjects else None
        result = check_chbmit(
            subjects=subjects,
            run_id=args.run_id,
            seizure_only=args.seizure_only,
            channel_level=args.channel_level,
            min_valid_channels=args.min_valid_channels,
        )
    elif args.dataset == "hmc":
        result = check_hmc_test(args.run_id)
    elif args.dataset == "nmt":
        result = check_nmt(args.run_id)
    else:
        result = check_bci(args.dataset, args.run_id)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
