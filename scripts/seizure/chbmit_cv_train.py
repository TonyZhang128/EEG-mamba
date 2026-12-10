#!/usr/bin/env python
"""CHB-MIT Primary Cohort 5x5 grouped CV (BP-002 v1.2)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.common.baselines.linear_svc import fit_baseline, predict_baseline
from src.common.preprocess.config import load_config, preprocessed_dir, run_dir, write_json
from src.common.preprocess.pipeline import _write_source_snapshot
from src.registry import get_adapter

META = {"window_id", "recording_id", "segment_id", "subject_id", "start", "end", "label", "label_name"}
ARMS = ("A0", "A1", "A2", "A3")
CAP = 100_000
EVALUATION_PROTOCOL = {
    "name": "cross_subject",
    "unit": "patient",
    "resampling": "stratified_kfold_5x5",
    "source": "BP-002 v1.2",
    "fit_scope": "train_fold_only",
    "test_used_for_model_selection": False,
}


def _feature_cols(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in META]


def _per_subject(test: pd.DataFrame, pred: np.ndarray) -> list[dict]:
    rows = []
    for subject in sorted(test["subject_id"].unique()):
        mask = test["subject_id"].to_numpy() == subject
        y = test["label"].to_numpy()[mask]
        p = pred[mask]
        if len(np.unique(y)) < 2:
            continue
        rows.append(
            {
                "subject_id": subject,
                "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y, p)),
                "n": int(mask.sum()),
            }
        )
    return rows


def _bootstrap(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    boots = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n_subjects": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocess-run", default="20261208-chbmit-primary-full-preprocess")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    cfg = load_config("configs/seizure/chbmit.yaml")
    preprocess_path = preprocessed_dir(cfg, args.preprocess_run)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + "_chbmit-primary-cv"
    path = run_dir(cfg, run_id)
    data_path = preprocessed_dir(cfg, run_id)
    if data_path.exists() or path.exists():
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    path.mkdir(parents=True)
    for sub in ("metadata", "logs"):
        (path / sub).mkdir(parents=True, exist_ok=True)

    index = pd.read_parquet(preprocess_path / "index.parquet").sort_values("window_id")
    masks = pd.read_parquet(preprocess_path / "masks" / "A3.parquet")
    valid = masks.loc[masks["valid"], ["window_id"]]
    meta = index[index["window_id"].isin(set(valid["window_id"]))].reset_index(drop=True)
    subjects = sorted(meta["subject_id"].unique())
    inventory = get_adapter("chbmit").inventory(cfg)
    strata = {unit.unit_id: unit.labels["stratum"] for unit in inventory.units if unit.unit_id in subjects}
    if len(subjects) != 22:
        raise RuntimeError(f"expected 22 primary patients, found {len(subjects)}")

    seeds = [42, 43, 44, 45, 46]
    fold_specs = []
    for repeat, seed in enumerate(seeds):
        y_units = [strata[s] for s in subjects]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_u, test_u) in enumerate(skf.split(subjects, y_units)):
            train_units = {subjects[i] for i in train_u}
            test_units = {subjects[i] for i in test_u}
            train_pos = np.where(meta["subject_id"].isin(train_units) & (meta["label"].to_numpy() == 1))[0]
            train_neg = np.where(meta["subject_id"].isin(train_units) & (meta["label"].to_numpy() == 0))[0]
            rng = np.random.default_rng(seed * 100 + fold)
            take_neg = min(len(train_neg), max(0, CAP - len(train_pos)))
            train_idx = np.concatenate([train_pos, rng.choice(train_neg, take_neg, replace=False)])
            test_idx = np.where(meta["subject_id"].isin(test_units))[0]
            fold_specs.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "seed": seed,
                    "train_units": sorted(train_units),
                    "test_units": sorted(test_units),
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "n_train_pos": len(train_pos),
                    "n_train_neg": int(take_neg),
                }
            )

    # Save fold assignment metadata without huge index arrays.
    write_json(
        data_path / "splits" / "cv.json",
        {
            "protocol": "BP-002 v1.2",
            "seeds": seeds,
            "folds": [
                {
                    k: v
                    for k, v in spec.items()
                    if k not in ("train_idx", "test_idx")
                }
                for spec in fold_specs
            ],
        },
    )

    metrics: dict = {}
    per_subject_all: dict = {}
    for kind in ("B1", "B1a"):
        for arm in ARMS:
            frame = pd.read_parquet(preprocess_path / "features" / f"{kind}_{arm}.parquet").sort_values("window_id")
            frame = frame[frame["window_id"].isin(set(valid["window_id"]))].reset_index(drop=True)
            if len(frame) != len(meta) or not (frame["window_id"].to_numpy() == meta["window_id"].to_numpy()).all():
                raise RuntimeError(f"{kind}_{arm}: feature rows do not align with valid window index")
            columns = _feature_cols(frame)
            x = frame[columns].to_numpy(np.float32)
            y = frame["label"].to_numpy(int)
            subject_arr = frame["subject_id"].to_numpy()
            repeat_scores: dict[int, list[dict]] = {r: [] for r in range(len(seeds))}
            for spec in fold_specs:
                train_idx = spec["train_idx"]
                test_idx = spec["test_idx"]
                scaler, clf = fit_baseline(x[train_idx], y[train_idx])
                pred = predict_baseline(scaler, clf, x[test_idx])
                test = pd.DataFrame(
                    {"subject_id": subject_arr[test_idx], "label": y[test_idx]}
                )
                repeat_scores[spec["repeat"]].extend(_per_subject(test, pred))
            per_subject_all[f"{kind}_{arm}"] = repeat_scores
            # Average each patient over five repeats, then summarize across patients.
            patient = {}
            for rows in repeat_scores.values():
                for row in rows:
                    patient.setdefault(row["subject_id"], []).append(row["macro_f1"])
            values = np.array([np.mean(v) for v in patient.values()])
            metrics[f"{kind}_{arm}"] = {
                "subject_macro_f1_mean": float(values.mean()),
                "subject_macro_f1_std": float(values.std()),
                "n_subjects": len(values),
            }

    # Paired A3-A0 per patient, averaged over repeats.
    def patient_values(key):
        out = {}
        for rows in per_subject_all[key].values():
            for row in rows:
                out.setdefault(row["subject_id"], []).append(row["macro_f1"])
        return {s: float(np.mean(v)) for s, v in out.items()}

    a3 = patient_values("B1_A3")
    a0 = patient_values("B1_A0")
    common = sorted(set(a3) & set(a0))
    delta = np.array([a3[s] - a0[s] for s in common])
    metrics["B1_A3_minus_A0"] = _bootstrap(delta)

    leakage = {
        "grouped_cv": True,
        "folds": 5,
        "repeats": 5,
        "patient_grouped": True,
        "imputer_fit_scope": "train patients only per fold",
        "scaler_fit_scope": "train patients only per fold",
        "test_labels_used_for_model_selection": False,
        "window_cap": CAP,
    }
    write_json(path / "metadata" / "leakage_audit.json", leakage)
    output = {
        "dataset": "chbmit",
        "run_id": run_id,
        "preprocess_run": args.preprocess_run,
        "protocol": "BP-002 v1.2",
        "cohort": "primary_22",
        "results": metrics,
        "leakage_audit": leakage,
        "evaluation_protocol": EVALUATION_PROTOCOL,
    }
    write_json(path / "metadata" / "evaluation_protocol.json", EVALUATION_PROTOCOL)
    output["source_snapshot"] = _write_source_snapshot(path)
    write_json(path / "metrics.json", output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
