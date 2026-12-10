#!/usr/bin/env python
"""CUCOVID LLAMANDO sensitivity: same split, same model, filtered windows."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.common.baselines.linear_svc import decision_baseline, fit_baseline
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
SFREQ = 128


def _llamando_intervals(events: list[dict]) -> list[tuple[float, float]]:
    out = []
    for row in events:
        onset = float(row["onset_s"])
        duration = float(row.get("duration_s", 0.0))
        if duration > 0:
            out.append((onset, onset + duration))
        else:
            out.append((onset - 2.0, onset + 2.0))
    return out


def _overlaps(start_s: float, end_s: float, intervals: list[tuple[float, float]]) -> bool:
    return any(start_s < b and end_s > a for a, b in intervals)


def _subject_metric_rows(decision, y, subjects) -> tuple[list[dict], dict]:
    rows = []
    for subject in sorted(set(subjects)):
        mask = np.asarray(subjects) == subject
        if not mask.any():
            continue
        score = float(np.mean(decision[mask]))
        rows.append({"subject": subject, "label": int(y[mask][0]), "score": score})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return rows, {"n_subjects": 0, "macro_f1": None, "balanced_accuracy": None, "auc": None}
    pred = (frame["score"].to_numpy() >= 0.0).astype(int)
    y_true = frame["label"].to_numpy()
    auc = None
    if len(np.unique(y_true)) == 2:
        auc = float(roc_auc_score(y_true, frame["score"].to_numpy()))
    return rows, {
        "n_subjects": len(frame),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "auc": auc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/clinical_binary/cucovid.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force-store", action="store_true")
    args = parser.parse_args()

    cfg = with_overrides(load_config(args.config), store_id="cucovid-full-v1")
    adapter = get_adapter("cucovid")
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_cucovid-llamando-sensitivity"
    run_path = run_dir(cfg, run_id)
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists() or run_path.exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    for sub in ("metadata", "logs"):
        (run_path / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("splits", "masks", "features"):
        (data_path / sub).mkdir(parents=True, exist_ok=True)
    write_json(run_path / "effective_config.json", cfg)
    write_json(data_path / "effective_config.json", cfg)
    stop_monitor, peak = _start_peak_monitor()

    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    write_split(data_path / "splits" / "fold-0.json", split)
    recordings = inventory.recordings
    manifest = build_or_open_store(cfg, recordings, adapter.load_recording, force=args.force_store)
    windows = windows_for_recordings(cfg, adapter, manifest, recordings)
    index = pd.DataFrame([w.as_row() for w in windows])
    index.to_parquet(data_path / "index.parquet", compression="zstd", index=False)

    extraction = extract_features(cfg, manifest, recordings, windows)
    masks_a3 = pd.concat(extraction["accumulators"]["masks"]["A3"], ignore_index=True)
    masks_a3.to_parquet(data_path / "masks" / "A3.parquet", compression="zstd", index=False)
    features = pd.concat(extraction["accumulators"]["A3"]["B1"], ignore_index=True)
    features.to_parquet(data_path / "features" / "B1_A3.parquet", compression="zstd", index=False)

    split_of = {unit: name for name in ("train", "val", "test") for unit in split[name]}
    group_of = {unit.unit_id: unit.labels["group"] for unit in inventory.units}
    llamando = {
        rec.unit_id: _llamando_intervals(rec.meta.get("llamando_events", []))
        for rec in inventory.recordings
    }

    merged = index.merge(
        masks_a3[["window_id", "valid"]], on="window_id", how="left"
    )
    merged["split"] = merged["subject_id"].map(split_of)
    merged["group"] = merged["subject_id"].map(group_of)
    merged["excluded_llamando"] = [
        _overlaps(start / SFREQ, end / SFREQ, llamando.get(subject, []))
        for subject, start, end in zip(merged["subject_id"], merged["start"], merged["end"])
    ]
    merged["usable"] = merged["valid"].fillna(False)
    merged["usable_sensitivity"] = merged["usable"] & ~merged["excluded_llamando"]

    loss = (
        merged.groupby(["split", "group"], as_index=False)
        .agg(
            windows=("window_id", "size"),
            usable_main=("usable", "sum"),
            excluded_llamando=("excluded_llamando", "sum"),
            usable_sensitivity=("usable_sensitivity", "sum"),
            subjects=("subject_id", "nunique"),
        )
    )
    loss["subjects_with_exclusion"] = [
        merged[
            (merged["split"] == row.split)
            & (merged["group"] == row.group)
            & merged["excluded_llamando"]
        ]["subject_id"].nunique()
        for row in loss.itertuples()
    ]
    loss.to_csv(run_path / "metadata" / "llamando_window_loss.csv", index=False)

    feature_columns = [column for column in features.columns if column not in META_COLUMNS]
    data = features.merge(
        merged[["window_id", "split", "excluded_llamando", "usable", "usable_sensitivity"]],
        on="window_id",
        how="left",
    )

    def subset(split_name: str, sensitivity: bool):
        flags = "usable_sensitivity" if sensitivity else "usable"
        frame = data[(data["split"] == split_name) & data[flags].fillna(False)]
        return (
            frame[feature_columns].to_numpy(dtype=np.float32),
            frame["label"].to_numpy(dtype=int),
            frame["subject_id"].to_numpy(),
        )

    x_train, y_train, _ = subset("train", False)
    x_train_s, y_train_s, _ = subset("train", True)
    x_test, y_test, subjects_test = subset("test", False)
    x_test_s, y_test_s, subjects_test_s = subset("test", True)

    scaler, clf = fit_baseline(x_train, y_train)
    decision_main = decision_baseline(scaler, clf, x_test)
    decision_same_model = decision_baseline(scaler, clf, x_test_s)
    scaler_s, clf_s = fit_baseline(x_train_s, y_train_s)
    decision_refit = decision_baseline(scaler_s, clf_s, x_test_s)

    rows_main, metrics_main = _subject_metric_rows(decision_main, y_test, subjects_test)
    _, metrics_same = _subject_metric_rows(decision_same_model, y_test_s, subjects_test_s)
    rows_refit, metrics_refit = _subject_metric_rows(decision_refit, y_test_s, subjects_test_s)

    pd.DataFrame(rows_main).to_csv(run_path / "metadata" / "subject_scores_main.csv", index=False)
    pd.DataFrame(rows_refit).to_csv(run_path / "metadata" / "subject_scores_llamando_excluded.csv", index=False)

    stop_monitor.set()
    summary = {
        "dataset": "cucovid",
        "run_id": run_id,
        "store_id": cfg["store_id"],
        "store_sha256": manifest["store_sha256"],
        "split_sha256": split_hash(split),
        "n_subjects": len(inventory.units),
        "windows": {
            "candidate": len(index),
            "a3_valid": int(merged["usable"].sum()),
            "train_main": len(y_train),
            "train_sensitivity": len(y_train_s),
            "test_main": len(y_test),
            "test_sensitivity": len(y_test_s),
        },
        "window_loss": loss.to_dict(orient="records"),
        "metrics": {
            "main_model_main_test": metrics_main,
            "main_model_llamando_filtered_test": metrics_same,
            "refit_on_filtered_train_llamando_filtered_test": metrics_refit,
        },
        "model": {
            "arm": "B1_A3",
            "classifier": "StandardScaler + LinearSVC(C=1.0, class_weight=balanced, max_iter=10000)",
            "n_iter": int(
                max(np.max(np.atleast_1d(clf.n_iter_)), np.max(np.atleast_1d(clf_s.n_iter_)))
            ),
        },
        "peak_memory_mb": round(peak[0] / (1024.0 * 1024.0), 1),
    }
    summary["source_snapshot"] = _write_source_snapshot(run_path)
    write_json(run_path / "run.json", summary)
    write_json(run_path / "metadata" / "sensitivity.json", summary["metrics"])
    (run_path / "logs" / "pilot.log").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
