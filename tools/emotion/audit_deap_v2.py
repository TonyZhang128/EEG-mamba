"""Replay EXP-001 from original MATLAB arrays, immutable split manifests and window CSVs."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from tools.emotion.deap_diagnostic_run import CACHE, dump, indices, load, recording, references

KEY = ["subject", "trial_index"]


def scores(y, p):
    pred = p >= 0.5
    cm = np.bincount(2 * y + pred, minlength=4).reshape(2, 2)

    def ratio(a, b):
        return np.divide(a, b, where=b != 0, out=np.zeros_like(a, dtype=float))

    tp = cm.diagonal()
    rec = ratio(tp, cm.sum(1)).mean()
    return {
        "macro_f1": ratio(2 * tp, cm.sum(1) + cm.sum(0)).mean(),
        "accuracy": float((pred == y).mean()),
        "precision": ratio(tp, cm.sum(0)).mean(),
        "recall": rec,
        "balanced_accuracy": rec if min(cm.sum(1)) else None,
        "roc_auc": roc_auc_score(y, p) if min(cm.sum(1)) else None,
        "confusion": cm.tolist(),
    }


def verify_summary(frame, expected):
    values = scores(frame.label.to_numpy(), frame.prob_high.to_numpy())
    for name, value in values.items():
        if value is None:
            assert expected[name] is None
        else:
            np.testing.assert_allclose(value, expected[name], atol=1e-10, rtol=0)


def main(run):
    cache = load_deap_cache()
    ratings = []
    source = load(CACHE / "source_sha256.json")
    for i, subject in enumerate(cache.subject_ids):
        f = Path("data/deapdata") / f"{subject}.mat"
        assert source[f.name] == sha256(f)
        mat = loadmat(f)
        assert mat["data"].shape == (40, 40, 8064) and mat["labels"].shape == (40, 4)
        np.testing.assert_array_equal(mat["data"][:, :32].astype("f4"), cache.x[i])
        np.testing.assert_array_equal(mat["labels"].astype("f4"), cache.y[i])
        assert np.isfinite(mat["data"][:, :32]).all()
        assert ((1 <= mat["labels"]) & (mat["labels"] <= 9)).all()
        ratings.append(mat["labels"])
    ratings = np.array(ratings)
    dump(
        run / "mat_audit.json",
        {
            "subject_files": source,
            "cache_shape": list(cache.x.shape),
            "labels": {
                t: {
                    "low": int((ratings[..., i] <= 5).sum()),
                    "equal": int((ratings[..., i] == 5).sum()),
                    "high": int((ratings[..., i] > 5).sum()),
                }
                for t, i in TASK_TO_INDEX.items()
            },
        },
    )
    report, split_hashes = [], {}
    fingerprints = load(run / "data.json")
    for d, summary in references():
        seed, protocol, task = (summary[k] for k in ("seed", "protocol", "task"))
        assert fingerprints == summary["data_sha256"]
        digest = sha256(d / "splits.json")
        assert (
            digest
            == summary["split_sha256"]
            == split_hashes.setdefault((protocol, task, seed), digest)
        )
        truth = ratings[..., TASK_TO_INDEX[task]] > 5
        expected_test = []
        for name, unit in load(d / "splits.json").items():
            sets = []
            for part in ("train", "validation", "test"):
                rows = unit[part]
                ids = indices(rows)
                assert len(ids) == len(set(ids))
                assert all(truth[s, t] == row["label"] for (s, t), row in zip(ids, rows))
                sets.append(set(ids))
            assert sum(map(len, sets)) == len(set.union(*sets))
            if protocol == "subject-independent":
                subjects = [{s for s, _ in group} for group in sets]
                assert list(map(len, subjects)) == [20, 6, 6] and len(set.union(*subjects)) == 32
                assert list(map(len, sets)) == [800, 240, 240]
            else:
                assert list(map(len, sets)) == [24, 8, 8] and all(
                    s == int(name[1:]) - 1 for s, t in set.union(*sets)
                )
            expected_test.extend((f"s{s + 1:02}", t) for s, t in sets[-1])
        trial = (
            pd.read_csv(d / "trial_predictions.csv", float_precision="round_trip")
            .set_index(KEY)
            .sort_index()
        )
        assert list(trial.index) == sorted(expected_test)
        windows = pd.read_csv(
            d / "window_predictions.csv", float_precision="round_trip"
        ).sort_values(KEY + ["window_index"])
        group = windows.groupby(KEY, sort=True)
        np.testing.assert_array_equal(windows.window_index, np.tile(np.arange(60), len(trial)))
        np.testing.assert_array_equal(windows.label, np.repeat(trial.label, 60))
        np.testing.assert_array_equal(windows.prediction, windows.prob_high >= 0.5)
        np.testing.assert_array_equal(trial.prediction, trial.prob_high >= 0.5)
        np.testing.assert_array_equal(
            trial.label, [truth[int(s[1:]) - 1, t] for s, t in trial.index]
        )
        np.testing.assert_allclose(
            trial.prob_high, group.prob_high.mean().reindex(trial.index), atol=1e-12, rtol=0
        )
        verify_summary(trial, summary["pooled_trials"])
        for s, frame in trial.groupby(level="subject"):
            verify_summary(frame, summary["per_subject"][s])
        for metric, aggregate in summary["subjects_macro"].items():
            values = [v[metric] for v in summary["per_subject"].values() if v[metric] is not None]
            assert len(values) == aggregate["n"]
            if values:
                np.testing.assert_allclose(np.mean(values), aggregate["mean"], atol=1e-12)
            if len(values) > 1:
                np.testing.assert_allclose(np.std(values, ddof=1), aggregate["std"], atol=1e-12)
        report.append(
            dict(
                run_id=d.name,
                trial_rows=len(trial),
                window_rows=len(windows),
                split_sha256=digest,
                trial_macro_f1=summary["pooled_trials"]["macro_f1"],
                window_macro_f1=scores(windows.label.values, windows.prob_high.values)["macro_f1"],
                brier=np.mean((trial.label - trial.prob_high) ** 2),
                mean_probability=trial.prob_high.mean(),
                prevalence=trial.label.mean(),
                predicted_high=trial.prediction.mean(),
                **{k: summary[k] for k in ["protocol", "task", "seed", "experiment"]},
            )
        )
        print(d.name)
    assert len(report) == 180 and len(split_hashes) == 20
    pd.DataFrame(report).to_csv(run / "audit.csv", index=False)


if __name__ == "__main__":
    with recording(
        "audit", {"source": "data/deapdata", "historical_runs": "runs/exp-001-v2-cuda"}
    ) as out:
        main(out)
