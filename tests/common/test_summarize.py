import json

import numpy as np
import pytest

from src.common.evaluation.summarize import _holm, summarize


def _write_summary(root, run_id, model, task, seed, subjects, offset=0.0):
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    per_subject = {
        subject: {
            "macro_f1": 0.5 + offset + i * 0.01,
            "accuracy": 0.55 + offset + i * 0.01,
            "roc_auc": 0.6 + offset + i * 0.01,
        }
        for i, subject in enumerate(subjects)
    }
    summary = {
        "run_id": run_id,
        "model": model,
        "task": task,
        "seed": seed,
        "subjects": subjects,
        "folds": [0, 1, 2, 3, 4],
        "per_subject": per_subject,
        "metrics": {},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def test_summarize_pairs_models(tmp_path) -> None:
    subjects = [f"s{i:02d}" for i in range(1, 6)]
    _write_summary(tmp_path, "20260101-000001_lstm_valence_s42", "lstm", "valence", 42, subjects)
    _write_summary(
        tmp_path,
        "20260101-000002_mamba_valence_s42",
        "mamba",
        "valence",
        42,
        subjects,
        offset=0.05,
    )

    output = summarize(tmp_path, ["valence"], min_subjects=5, n_boot=100)
    task = output["tasks"]["valence"]
    assert task["models"]["lstm"]["n_seeds"] == 1
    assert task["models"]["mamba"]["n_seeds"] == 1
    assert task["paired"]["n_subjects"] == 5
    diff = task["paired"]["metrics"]["macro_f1"]["diff_mean"]
    assert diff == pytest.approx(0.05)
    assert np.isfinite(task["paired"]["metrics"]["macro_f1"]["wilcoxon_p"])


def test_summarize_filters_small_runs(tmp_path) -> None:
    subjects = ["s01", "s02"]
    _write_summary(tmp_path, "20260101-000001_lstm_valence_s42", "lstm", "valence", 42, subjects)
    output = summarize(tmp_path, ["valence"], min_subjects=5, n_boot=10)
    assert output["tasks"]["valence"]["models"] == {}


def test_holm_correction() -> None:
    adjusted = _holm([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)
