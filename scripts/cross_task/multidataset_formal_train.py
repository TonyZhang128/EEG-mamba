#!/usr/bin/env python
"""Formal BP-002 training/evaluation on a completed full-preprocess Run."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.common.baselines.linear_svc import decision_baseline, fit_baseline, predict_baseline
from src.common.features.riemannian import fit_tangent, transform_tangent
from src.common.preprocess.config import (
    dataset_config,
    load_config,
    preprocessed_dir,
    run_dir,
    write_json,
)
from src.common.preprocess.pipeline import _write_source_snapshot
from src.common.preprocess.splits import load_split

META = {
    "window_id",
    "recording_id",
    "segment_id",
    "subject_id",
    "start",
    "end",
    "label",
    "label_name",
}
ARMS = ("A0", "A1", "A2", "A3")
EVALUATION_PROTOCOLS = {
    "cucovid": {
        "name": "cross_subject",
        "unit": "subject",
        "resampling": "single_holdout",
    },
    "hmc": {
        "name": "cross_subject",
        "unit": "subject",
        "resampling": "single_holdout",
    },
    "nmt": {
        "name": "cross_subject",
        "unit": "subject",
        "resampling": "single_holdout",
    },
    "bci2a": {
        "name": "cross_subject",
        "unit": "subject",
        "resampling": "leave_one_subject_out",
    },
    "bci2b": {
        "name": "cross_subject",
        "unit": "subject",
        "resampling": "leave_one_subject_out",
    },
}


def _feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in META]


def _metrics(y_true, y_pred, y_score=None, labels=None) -> dict:
    labels = labels or sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "n": len(y_true),
    }
    if y_score is not None and len(set(y_true.tolist())) > 1:
        try:
            if len(labels) == 2:
                out["auc"] = float(roc_auc_score(y_true, y_score))
            else:
                out["auc"] = float(
                    roc_auc_score(y_true, y_score, multi_class="ovr", average="macro", labels=labels)
                )
        except ValueError:
            out["auc"] = None
    return out


def _subject_scores(decision, y, subjects) -> pd.DataFrame:
    rows = []
    for subject in sorted(set(subjects.tolist())):
        mask = subjects == subject
        rows.append(
            {
                "subject_id": subject,
                "label": int(y[mask][0]),
                "score": float(np.mean(decision[mask])),
            }
        )
    return pd.DataFrame(rows)


def _bootstrap_delta(scores_a3: pd.DataFrame, scores_a0: pd.DataFrame, n_boot: int = 10000, seed: int = 42) -> dict:
    merged = scores_a3.merge(scores_a0, on="subject_id", suffixes=("_a3", "_a0"))
    if len(merged) == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n_subjects": 0}
    y = merged["label_a3"].to_numpy()
    pred_a3 = (merged["score_a3"].to_numpy() >= 0).astype(int)
    pred_a0 = (merged["score_a0"].to_numpy() >= 0).astype(int)
    delta = float(
        f1_score(y, pred_a3, average="macro", zero_division=0)
        - f1_score(y, pred_a0, average="macro", zero_division=0)
    )
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        values.append(
            f1_score(y[idx], pred_a3[idx], average="macro", zero_division=0)
            - f1_score(y[idx], pred_a0[idx], average="macro", zero_division=0)
        )
    return {
        "mean": delta,
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
        "n_subjects": len(merged),
    }


def _load(run_path: Path, kind: str, arm: str) -> pd.DataFrame:
    return pd.read_parquet(run_path / "features" / f"{kind}_{arm}.parquet")


def _limit_train_windows(train: pd.DataFrame, max_windows: int, seed: int = 42) -> pd.DataFrame:
    """Per-recording stratified subsample of training windows (BP window cap)."""
    if len(train) <= max_windows:
        return train
    rng = np.random.default_rng(seed)
    groups = list(train.groupby("recording_id", sort=True))
    total = len(train)
    picked = []
    for recording_id, group in groups:
        quota = max(1, int(round(len(group) / total * max_windows)))
        quota = min(quota, len(group))
        picked.append(rng.choice(group.index.to_numpy(), quota, replace=False))
    ids = np.concatenate(picked)
    if len(ids) > max_windows:
        ids = rng.choice(ids, max_windows, replace=False)
    return train.loc[ids]


def _valid_ids(run_path: Path) -> set[str]:
    mask = pd.read_parquet(run_path / "masks" / "A3.parquet")
    return set(mask.loc[mask["valid"], "window_id"])


def train_holdout(cfg: dict, run_path: Path) -> dict:
    split = load_split(run_path / "splits" / "fold-0.json")
    train_units = set(split["train"])
    test_units = set(split["test"])
    valid = _valid_ids(run_path)
    labels = sorted({int(v) for v in cfg["labels"]}) if cfg["name"].startswith("bci") else [0, 1]
    train_ids = None
    cap = int(cfg.get("window", {}).get("train_cap", 0) or 0)
    if cap:
        index = pd.read_parquet(run_path / "index.parquet")
        train_index = index[
            index["subject_id"].isin(train_units) & index["window_id"].isin(valid)
        ]
        sampled = _limit_train_windows(train_index, cap)
        train_ids = set(sampled["window_id"])
    results = {}
    scores = {}
    for kind in ("B1", "B1a"):
        for arm in ARMS:
            frame = _load(run_path, kind, arm)
            frame = frame[frame["window_id"].isin(valid)]
            train = frame[frame["subject_id"].isin(train_units)]
            if train_ids is not None:
                train = train[train["window_id"].isin(train_ids)]
            test = frame[frame["subject_id"].isin(test_units)]
            cols = _feature_columns(frame)
            scaler, clf = fit_baseline(train[cols].to_numpy(np.float32), train["label"].to_numpy(int))
            decision = decision_baseline(scaler, clf, test[cols].to_numpy(np.float32))
            subject = _subject_scores(decision, test["label"].to_numpy(int), test["subject_id"].to_numpy())
            scores[f"{kind}_{arm}"] = subject
            results[f"{kind}_{arm}"] = _metrics(
                subject["label"].to_numpy(int),
                (subject["score"].to_numpy() >= 0).astype(int),
                subject["score"].to_numpy(float),
                [0, 1] if len(labels) == 2 else labels,
            )
    results["B1_A3_minus_A0"] = _bootstrap_delta(scores["B1_A3"], scores["B1_A0"])
    return {
        "results": results,
        "scores": {k: v.to_dict(orient="records") for k, v in scores.items()},
        "train_window_cap": {"max": cap or None, "used": len(train_ids) if train_ids else None},
    }


def train_loso(cfg: dict, run_path: Path) -> dict:
    valid = _valid_ids(run_path)
    units = sorted({str(u) for u in pd.read_parquet(run_path / "index.parquet")["subject_id"].unique()})
    labels = sorted(int(v) for v in cfg["labels"])
    results = {}
    per_subject = []
    for test_unit in units:
        train_units = [u for u in units if u != test_unit]
        fold = {}
        for arm in ARMS:
            frame = _load(run_path, "B1", arm)
            frame = frame[frame["window_id"].isin(valid)]
            train = frame[frame["subject_id"].isin(train_units)]
            test = frame[frame["subject_id"] == test_unit]
            cols = _feature_columns(frame)
            scaler, clf = fit_baseline(train[cols].to_numpy(np.float32), train["label"].to_numpy(int))
            pred = predict_baseline(scaler, clf, test[cols].to_numpy(np.float32))
            fold[arm] = {
                "macro_f1": float(f1_score(test["label"], pred, labels=labels, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(test["label"], pred)),
                "n": len(test),
            }
            if cfg["features"].get("b3"):
                b3 = _load(run_path, "B3", arm)
                b3 = b3[b3["window_id"].isin(valid)]
                btrain = b3[b3["subject_id"].isin(train_units)]
                btest = b3[b3["subject_id"] == test_unit]
                bcols = _feature_columns(b3)
                model = fit_tangent(btrain[bcols].to_numpy(np.float32))
                xtr = transform_tangent(model, btrain[bcols].to_numpy(np.float32))
                xte = transform_tangent(model, btest[bcols].to_numpy(np.float32))
                bscaler, bclf = fit_baseline(xtr, btrain["label"].to_numpy(int))
                bpred = predict_baseline(bscaler, bclf, xte)
                fold[f"B3_{arm}"] = {
                    "macro_f1": float(f1_score(btest["label"], bpred, labels=labels, average="macro", zero_division=0)),
                    "balanced_accuracy": float(balanced_accuracy_score(btest["label"], bpred)),
                    "n": len(btest),
                }
        per_subject.append({"subject_id": test_unit, **fold})
    for key in per_subject[0]:
        if key == "subject_id":
            continue
        vals = [row[key]["macro_f1"] for row in per_subject]
        results[key] = {
            "mean_macro_f1": float(np.mean(vals)),
            "std_macro_f1": float(np.std(vals)),
            "n_subjects": len(vals),
        }
    return {"per_subject": per_subject, "aggregate": results, "n_subjects": len(units)}


def train_holdout_hmc(cfg: dict, run_path: Path) -> dict:
    split = load_split(run_path / "splits" / "fold-0.json")
    train_units = set(split["train"])
    test_units = set(split["test"])
    valid = _valid_ids(run_path)
    labels = list(range(len(cfg["labels"])))
    results = {}
    for kind in ("B1", "B1a"):
        for arm in ARMS:
            frame = _load(run_path, kind, arm)
            frame = frame[frame["window_id"].isin(valid)]
            train = frame[frame["subject_id"].isin(train_units)]
            test = frame[frame["subject_id"].isin(test_units)]
            cols = _feature_columns(frame)
            scaler, clf = fit_baseline(train[cols].to_numpy(np.float32), train["label"].to_numpy(int))
            pred = predict_baseline(scaler, clf, test[cols].to_numpy(np.float32))
            per_subject = []
            for subject in sorted(test["subject_id"].unique()):
                mask = test["subject_id"].to_numpy() == subject
                per_subject.append(
                    {
                        "subject_id": subject,
                        "macro_f1": float(f1_score(test["label"].to_numpy()[mask], pred[mask], labels=labels, average="macro", zero_division=0)),
                        "balanced_accuracy": float(balanced_accuracy_score(test["label"].to_numpy()[mask], pred[mask])),
                        "n": int(mask.sum()),
                    }
                )
            results[f"{kind}_{arm}"] = {
                "pooled": _metrics(test["label"].to_numpy(int), pred, None, labels),
                "subject_macro_f1_mean": float(np.mean([row["macro_f1"] for row in per_subject])),
                "subject_macro_f1_std": float(np.std([row["macro_f1"] for row in per_subject])),
                "n_subjects": len(per_subject),
                "per_subject": per_subject,
            }
    return {"results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cucovid", "bci2a", "bci2b", "hmc", "nmt"])
    parser.add_argument("--preprocess-run", required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    cfg = load_config(dataset_config(args.dataset))
    preprocess_path = preprocessed_dir(cfg, args.preprocess_run)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{args.dataset}-formal"
    path = run_dir(cfg, run_id)
    path.mkdir(parents=True)
    (path / "metadata").mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(parents=True, exist_ok=True)
    output = {
        "dataset": args.dataset,
        "run_id": run_id,
        "preprocess_run": args.preprocess_run,
        "protocol": "BP-002 v1.3",
    }
    if args.dataset in ("cucovid", "nmt"):
        output.update(train_holdout(cfg, preprocess_path))
    elif args.dataset == "hmc":
        output.update(train_holdout_hmc(cfg, preprocess_path))
    elif args.dataset in ("bci2a", "bci2b"):
        output.update(train_loso(cfg, preprocess_path))
    else:
        raise NotImplementedError(args.dataset)
    evaluation_protocol = {
        **EVALUATION_PROTOCOLS[args.dataset],
        "source": "BP-002 v1.3",
        "fit_scope": "train_fold_only",
        "test_used_for_model_selection": False,
    }
    output["evaluation_protocol"] = evaluation_protocol
    write_json(path / "metadata" / "evaluation_protocol.json", evaluation_protocol)
    if args.dataset in ("cucovid", "hmc", "nmt"):
        split = load_split(preprocess_path / "splits" / "fold-0.json")
        train, test = set(split["train"]), set(split["test"])
        audit = {
            "split_disjoint": not (train & test),
            "train_subjects": len(train),
            "test_subjects": len(test),
            "imputer_fit_scope": "train units only (fit_baseline)",
            "scaler_fit_scope": "train units only (fit_baseline)",
            "test_labels_used_for_model_selection": False,
        }
    else:
        audit = {
            "loso": True,
            "folds": 9,
            "test_subject_excluded_from_train_per_fold": True,
            "imputer_fit_scope": "train subjects only (fit_baseline per fold)",
            "scaler_fit_scope": "train subjects only (fit_baseline per fold)",
            "test_labels_used_for_model_selection": False,
        }
    write_json(path / "metadata" / "leakage_audit.json", audit)
    output["leakage_audit"] = audit
    output["source_snapshot"] = _write_source_snapshot(path)
    write_json(path / "metrics.json", output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
