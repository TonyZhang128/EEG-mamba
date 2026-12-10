from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

METRIC_NAMES = ("accuracy", "macro_f1", "roc_auc")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Binary metrics from positive-class probabilities."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_prob = np.asarray(y_prob).astype(np.float64)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def aggregate_subject_folds(
    fold_metrics: list[dict[str, float]],
) -> dict[str, float]:
    """Mean over folds for one subject."""
    return {name: float(np.mean([m[name] for m in fold_metrics])) for name in METRIC_NAMES}


def summarize_subjects(
    per_subject: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Mean ± std across subjects (std with ddof=1)."""
    summary: dict[str, dict[str, float]] = {}
    for name in METRIC_NAMES:
        values = np.array([m[name] for m in per_subject.values()], dtype=np.float64)
        summary[name] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)),
            "n_subjects": int(np.isfinite(values).sum()),
        }
    return summary
