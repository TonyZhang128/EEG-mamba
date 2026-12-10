"""Trial-level BP-001 v2.0 metrics with explicit class support."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.common.evaluation.metrics import compute_metrics

METRICS = ("accuracy", "precision", "recall", "macro_f1", "balanced_accuracy", "roc_auc")


def binary_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    matrices = confusion_matrix(y, pred, labels=[0, 1])
    support = matrices.sum(axis=1)
    # For a split with only one true class, retain explicit labels for macro-F1
    # and macro precision/recall. Balanced accuracy and AUC require both classes.
    result = (
        compute_metrics(y, prob)
        if np.all(support)
        else {
            "accuracy": float((y == pred).mean()),
            "roc_auc": None,
        }
    )
    if not np.all(support):
        denominators = support + matrices.sum(axis=0)
        f1_by_class = np.divide(
            2 * matrices.diagonal(),
            denominators,
            out=np.zeros(2),
            where=denominators != 0,
        )
        result["macro_f1"] = float(f1_by_class.mean())
    recall = float(recall_score(y, pred, labels=[0, 1], average="macro", zero_division=0))
    result.update(
        precision=float(precision_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        recall=recall,
        balanced_accuracy=recall if np.all(support) else None,
        support=support.tolist(),
        confusion=matrices.tolist(),
    )
    return result


def aggregate_trials(rows: list[dict], n_trials: int) -> np.ndarray:
    index = [row["trial_index"] for row in rows]
    return np.bincount(
        index, weights=[row["prob_high"] for row in rows], minlength=n_trials
    ) / np.bincount(index, minlength=n_trials)


def describe(rows: list[dict]) -> dict:
    summary = {}
    for name in METRICS:
        values = [row[name] for row in rows if row[name] is not None]
        summary[name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n": len(values),
        }
    return summary
