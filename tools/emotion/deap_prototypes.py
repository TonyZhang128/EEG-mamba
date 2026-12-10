"""Preprocessing alternatives on the archived validation rows; never used in the baseline table."""

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.training.deap_classical import classifier, macro, probabilities
from tools.emotion.deap_diagnostic_data import feature_bank, frames
from tools.emotion.deap_diagnostic_run import dump, indices, load, recording, references


def main(out):
    cache = load_deap_cache()
    refs = {
        (s["protocol"], s["task"]): load(d / "splits.json")
        for d, s in references()
        if s["seed"] == 42 and s["experiment"] == "eegnet"
    }
    summaries = []
    tic = time.monotonic()
    banks = {"60s_1s": feature_bank(cache, range(32), ["de"])["de"]}
    for key, sec, base in [("63s_1s", 1, True), ("60s_4s", 4, False)]:
        banks[key] = feature_bank(cache, range(4), ["de"], seconds=sec, include_base=base)["de"]
    dump(out / "feature_cost.json", {"seconds": time.monotonic() - tic, "gpu_seconds": 0})

    def evaluate(task, s, arm, bank, train, val, scale_rows=None):
        tic = time.monotonic()

        def stack(rows):
            return np.stack([bank[idx] for idx in indices(rows)])

        x = stack(train)
        scale_x = x if scale_rows is None else stack(scale_rows)
        scale = StandardScaler().fit(scale_x.reshape(-1, x.shape[-1]))
        labels = np.array([r["label"] for r in train])
        model = classifier("lr", 0.1, 42).fit(scale.transform(x.mean(1)), labels)
        p = probabilities(model, scale, stack(val))
        w, t = frames(val, p, arm)
        d = out / task / s / arm
        d.mkdir(parents=True)
        dump(
            d / "splits.json",
            {"train": train, "evaluation": val, "scaler_fit": scale_rows or train},
        )
        joblib.dump((model, scale), d / "model.joblib", compress=1)
        w.to_csv(d / "window_predictions.csv.gz", index=False)
        t.to_csv(d / "trial_predictions.csv", index=False)
        summaries.append(
            {
                "task": task,
                "subject": s,
                "arm": arm,
                "train": len(train),
                "eval": len(val),
                "macro_f1": macro(t.label.values, t.prediction),
                "accuracy": (t.label == t.prediction).mean(),
                "seconds": time.monotonic() - tic,
            }
        )

    for task, j in TASK_TO_INDEX.items():
        groups = refs["subject-dependent", task]
        global_rows = [r for unit in groups.values() for r in unit["train"]]
        bank = banks["60s_1s"]
        for i in range(4):
            s = cache.subject_ids[i]
            tr, va = groups[s]["train"], groups[s]["validation"]
            for name, b in banks.items():
                evaluate(task, s, name, b, tr, va)
            evaluate(task, s, "global_z", bank, tr, va, global_rows)

            def eligible(rows, ratings):
                return [r for r in rows if ratings[r["trial_index"]] != 5]

            evaluate(task, s, "keep5_common_val", bank, tr, eligible(va, cache.y[i, :, j]))
            evaluate(
                task,
                s,
                "drop5_common_val",
                bank,
                eligible(tr, cache.y[i, :, j]),
                eligible(va, cache.y[i, :, j]),
            )
            if i == 0:
                tiny = [r for c in (0, 1) for r in [z for z in tr if z["label"] == c][:2]]
                evaluate(task, s, "memorize_4_train_trials", bank, tiny, tiny)
        partition = next(iter(refs["subject-independent", task].values()))
        # Use two archived validation subjects as prototype targets. Reserve the six archived
        # test subjects entirely in both arms; only the number of training subjects changes.
        targets = sorted({r["subject"] for r in partition["validation"]})[:2]
        for s in targets:
            va = [r for r in partition["validation"] if r["subject"] == s]
            tr = partition["train"]
            additional = [r for r in partition["validation"] if r["subject"] != s]
            evaluate(task, s, "holdout20", bank, tr, va)
            evaluate(task, s, "loso25_inner6", bank, tr + additional, va)
    pd.DataFrame(summaries).to_csv(out / "prototype.csv", index=False)


if __name__ == "__main__":
    with (
        recording(
            "prototype",
            {
                "seed": 42,
                "subjects": [1, 2, 3, 4],
                "holdout_targets": "first two validation IDs",
                "C": 0.1,
                "device": "cpu",
                "evaluation": "validation only; sanity uses train",
            },
        ) as out,
        threadpool_limits(1),
    ):
        main(out)
