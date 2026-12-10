"""Replace the cross-subject split, feature, training unit, scaling and classifier in order."""

import argparse
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.training.deap_classical import macro
from tools.emotion.deap_diagnostic_data import feature_bank, frames
from tools.emotion.deap_diagnostic_run import dump, indices, load, recording, references


def trial_rows(subject_list, ratings):
    return [
        {"subject": s, "trial_index": t, "label": int(ratings[int(s[1:]) - 1, t] > 5)}
        for s in subject_list
        for t in range(40)
    ]


def main(paper, out):
    cache = load_deap_cache()
    project = feature_bank(cache, range(32), ["de_lds"])["de_lds"]
    source = np.load(paper / "de_lds.npy", mmap_mode="r")
    assert sha256(paper / "de_lds.npy") == load(paper / "sha256.json")["de_lds.npy"]
    results = []
    for task, j in TASK_TO_INDEX.items():
        archive = next(
            d
            for d, s in references()
            if s["task"] == task
            and s["protocol"] == "subject-independent"
            and s["experiment"] == "dgcnn_de_lds"
            and s["seed"] == 42
        )
        bp = next(iter(load(archive / "splits.json").values()))
        subjects = load(paper / task / "splits.json")

        official = {
            k: trial_rows(subjects["val" if k == "validation" else k][0], cache.y[..., j])
            for k in bp
        }
        for arm, split, bank, train_unit, scale in [
            ("archive", bp, project, "trial", True),
            ("split", official, project, "trial", True),
            ("feature", official, source, "trial", True),
            ("window_fit", official, source, "window", True),
            ("unscaled", official, source, "window", False),
            ("official_svm", official, source, "window", False),
        ]:
            dest = out / task / arm
            dest.mkdir(parents=True)
            dump(dest / "splits.json", split)
            train, test = split["train"], split["test"]
            a = np.stack([bank[k] for k in indices(train)])
            b = np.stack([bank[k] for k in indices(test)])
            labels = np.array([r["label"] for r in train])
            scaler = None
            if scale:
                scaler = StandardScaler().fit(a.reshape(-1, 160))
                a = scaler.transform(a.reshape(-1, 160)).reshape(a.shape)
                b = scaler.transform(b.reshape(-1, 160)).reshape(b.shape)
            if arm == "official_svm":
                model = joblib.load(paper / task / "model.joblib")
                shutil.copy(paper / task / "model.joblib", dest / "model.joblib")
                margin = model.decision_function(b.reshape(-1, 160))
            else:
                x, y = (
                    (a.mean(1), labels)
                    if train_unit == "trial"
                    else (a.reshape(-1, 160), np.repeat(labels, 60))
                )
                model = LogisticRegression(C=0.1, solver="liblinear", random_state=42).fit(x, y)
                joblib.dump((model, scaler), dest / "model.joblib", compress=1)
                margin = (
                    np.einsum("ij,j->i", b.reshape(-1, 160), model.coef_[0]) + model.intercept_[0]
                )
            w, t = frames(test, expit(margin).reshape(-1, 60), arm)
            t["positive_vote"] = (margin >= 0).reshape(-1, 60).mean(1)
            w.to_csv(dest / "window_predictions.csv.gz", index=False)
            t.to_csv(dest / "trial_predictions.csv", index=False)
            results.append(
                {
                    "task": task,
                    "arm": arm,
                    "pooled_window": macro(w.label.values, w.prediction.values),
                    "pooled_trial": macro(t.label.values, t.prediction.values),
                    "subject_trial": np.mean(
                        [
                            macro(g.label.values, g.prediction.values)
                            for _, g in t.groupby("subject")
                        ]
                    ),
                    "subject_trial_vote": np.mean(
                        [
                            macro(g.label.values, g.positive_vote.values >= 0.5)
                            for _, g in t.groupby("subject")
                        ]
                    ),
                }
            )
        print(task, flush=True)
    pd.DataFrame(results).to_csv(out / "results.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    args = parser.parse_args()
    with (
        recording(
            "cross-parity",
            {
                "paper": str(args.paper),
                "seed_archive": 42,
                "seed_paper": 2024,
                "C_lr": 0.1,
                "threads": 1,
            },
        ) as out,
        threadpool_limits(1),
    ):
        main(args.paper, out)
