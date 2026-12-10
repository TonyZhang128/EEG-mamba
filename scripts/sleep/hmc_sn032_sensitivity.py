#!/usr/bin/env python
"""HMC train/validation coverage table and SN032 sensitivity analysis."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from src.common.baselines.linear_svc import fit_baseline, predict_baseline
from src.common.preprocess.config import (
    load_config,
    preprocessed_dir,
    run_dir,
    with_overrides,
    write_json,
)
from src.common.preprocess.pipeline import (
    _start_peak_monitor,
    _write_source_snapshot,
    extract_features,
    windows_for_recordings,
)
from src.common.preprocess.splits import build_split, split_hash, write_split
from src.common.preprocess.store import build_or_open_store
from src.registry import get_adapter

META_COLUMNS = {
    "window_id",
    "recording_id",
    "segment_id",
    "subject_id",
    "start",
    "end",
    "label",
    "label_name",
}


def _subject_metrics(y_true, y_pred, subjects, labels):
    rows = []
    for subject in sorted(set(subjects)):
        mask = np.asarray(subjects) == subject
        if len(np.unique(y_true[mask])) < 2:
            continue
        rows.append(
            {
                "subject": subject,
                "macro_f1": float(f1_score(y_true[mask], y_pred[mask], labels=labels, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true[mask], y_pred[mask])),
                "n_epochs": int(mask.sum()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sleep/hmc.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force-store", action="store_true")
    args = parser.parse_args()

    cfg = with_overrides(load_config(args.config), store_id="hmc-trainval-v1")
    adapter = get_adapter("hmc")
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_hmc-sn032-sensitivity"
    run_path = run_dir(cfg, run_id)
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists() or run_path.exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    for sub in ("metadata", "logs"):
        (run_path / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("splits", "masks"):
        (data_path / sub).mkdir(parents=True, exist_ok=True)
    write_json(run_path / "effective_config.json", cfg)
    write_json(data_path / "effective_config.json", cfg)
    stop_monitor, peak = _start_peak_monitor()

    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    write_split(data_path / "splits" / "fold-0.json", split)
    units = set(split["train"]) | set(split["val"])
    recordings = [rec for rec in inventory.recordings if rec.unit_id in units]
    manifest = build_or_open_store(cfg, recordings, adapter.load_recording, force=args.force_store)
    windows = windows_for_recordings(cfg, adapter, manifest, recordings)
    index = pd.DataFrame([w.as_row() for w in windows])
    index.to_parquet(data_path / "index.parquet", compression="zstd", index=False)

    extraction = extract_features(cfg, manifest, recordings, windows)
    masks = pd.concat(extraction["accumulators"]["masks"]["A2"], ignore_index=True)
    masks.to_parquet(data_path / "masks" / "A2.parquet", compression="zstd", index=False)
    merged = index.merge(masks[["window_id", "valid", "clipped", "amp_mad", "high_amplitude"]], on="window_id")

    split_of = {unit: name for name in ("train", "val", "test") for unit in split[name]}
    coverage = (
        merged.assign(split=merged["subject_id"].map(split_of))
        .groupby(["subject_id", "split", "label_name"], as_index=False)
        .agg(
            candidate=("window_id", "size"),
            valid=("valid", "sum"),
            clipped=("clipped", "sum"),
            amp_mad=("amp_mad", "sum"),
            high_amplitude=("high_amplitude", "sum"),
        )
    )
    coverage["retention"] = coverage["valid"] / coverage["candidate"]
    coverage.to_csv(run_path / "metadata" / "hmc_coverage_by_subject_stage.csv", index=False)
    coverage_summary = (
        coverage.groupby(["split", "label_name"], as_index=False)[["candidate", "valid", "clipped", "amp_mad", "high_amplitude"]]
        .sum()
    )
    coverage_summary["retention"] = coverage_summary["valid"] / coverage_summary["candidate"]

    features = pd.concat(extraction["accumulators"]["A3"]["B1"], ignore_index=True)
    feature_columns = [column for column in features.columns if column not in META_COLUMNS]
    valid_ids = set(masks.loc[masks["valid"], "window_id"])
    features = features[features["window_id"].isin(valid_ids)].copy()

    labels = list(range(len(cfg["labels"])))
    train_units = set(split["train"])
    val_units = set(split["val"])
    if "SN032" not in train_units:
        raise RuntimeError("SN032 is not in the train split; sensitivity is undefined")

    def subset(units_):
        frame = features[features["subject_id"].isin(units_)]
        return (
            frame[feature_columns].to_numpy(dtype=np.float32),
            frame["label"].to_numpy(dtype=int),
            frame["subject_id"].to_numpy(),
        )

    x_train, y_train, _ = subset(train_units)
    x_train_no, y_train_no, _ = subset(train_units - {"SN032"})
    x_val, y_val, subjects_val = subset(val_units)

    results = {}
    for name, x_fit, y_fit in (
        ("include_sn032", x_train, y_train),
        ("exclude_sn032", x_train_no, y_train_no),
    ):
        scaler, clf = fit_baseline(x_fit, y_fit)
        pred = predict_baseline(scaler, clf, x_val)
        per_subject = _subject_metrics(y_val, pred, subjects_val, labels)
        results[name] = {
            "n_train_windows": len(y_fit),
            "n_val_windows": len(y_val),
            "pooled_macro_f1": float(f1_score(y_val, pred, labels=labels, average="macro", zero_division=0)),
            "pooled_balanced_accuracy": float(balanced_accuracy_score(y_val, pred)),
            "per_class_f1": {
                str(label): float(value)
                for label, value in zip(labels, f1_score(y_val, pred, labels=labels, average=None, zero_division=0))
            },
            "subject_macro_f1_mean": float(np.mean([row["macro_f1"] for row in per_subject])),
            "subject_macro_f1_std": float(np.std([row["macro_f1"] for row in per_subject])),
            "n_subjects": len(per_subject),
            "n_iter": int(np.max(np.atleast_1d(clf.n_iter_))),
        }
        results[name]["per_subject"] = per_subject

    stop_monitor.set()
    summary = {
        "dataset": "hmc",
        "run_id": run_id,
        "store_id": cfg["store_id"],
        "store_sha256": manifest["store_sha256"],
        "split_sha256": split_hash(split),
        "subjects": {"train": len(split["train"]), "val": len(split["val"])},
        "windows": {
            "candidate": len(index),
            "valid_a2": int(masks["valid"].sum()),
            "train_valid": len(y_train),
            "val_valid": len(y_val),
        },
        "coverage_summary": coverage_summary.to_dict(orient="records"),
        "sn032_coverage": coverage[coverage["subject_id"] == "SN032"].to_dict(orient="records"),
        "sensitivity": results,
        "peak_memory_mb": round(peak[0] / (1024.0 * 1024.0), 1),
    }
    summary["source_snapshot"] = _write_source_snapshot(run_path)
    write_json(run_path / "run.json", summary)
    write_json(run_path / "metadata" / "sensitivity.json", results)
    (run_path / "logs" / "pilot.log").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
