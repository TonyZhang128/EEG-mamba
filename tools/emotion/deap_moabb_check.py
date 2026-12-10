"""Exercise the MOABB within-session splitter on real DEAP trial rows without downloading EEG."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.training.deap_classical import classifier, probabilities
from tools.emotion.deap_diagnostic_data import feature_bank, frames
from tools.emotion.deap_diagnostic_run import dump, recording


def main(repo, run):
    # Load the two unmodified upstream modules in their namespace, without requiring
    # unrelated dataset downloaders or changing the locked project environment.
    upstream = run / "upstream"
    modules = upstream / "moabb/evaluations"
    modules.mkdir(parents=True)
    for name in ["splitters.py", "protocols.py"]:
        shutil.copyfile(repo / "moabb/evaluations" / name, modules / name)
    shutil.copyfile(repo / "LICENSE", upstream / "LICENSE")
    sys.path.insert(0, str(upstream.resolve()))
    from moabb.evaluations.splitters import WithinSessionSplitter

    cache = load_deap_cache()
    bank = feature_bank(cache, [0], ["de"])["de"]
    data = np.stack([bank[0, t] for t in range(40)])
    y = (cache.y[0, :, 0] > 5).astype(int)
    meta = pd.DataFrame({"subject": ["s01"] * 40, "session": ["0"] * 40})
    splitter = WithinSessionSplitter(n_folds=5, shuffle=True, random_state=404)
    summary = []
    all_test = []
    for fold, (train, test) in enumerate(splitter.split(y, meta)):
        assert not set(train) & set(test)
        all_test.extend(test)
        dest = run / str(fold)
        dest.mkdir()
        dump(dest / "splits.json", {"train": train.tolist(), "test": test.tolist()})
        scaler = StandardScaler().fit(data[train].reshape(-1, 160))
        model = classifier("lr", 0.1, 404).fit(scaler.transform(data[train].mean(1)), y[train])
        p = probabilities(model, scaler, data[test])
        rows = [{"subject": "s01", "trial_index": int(t), "label": int(y[t])} for t in test]
        windows, trials = frames(rows, p, "de_lr")
        windows.to_csv(dest / "window_predictions.csv", index=False)
        trials.to_csv(dest / "trial_predictions.csv", index=False)
        joblib.dump((model, scaler), dest / "model.joblib")
        summary.append(roc_auc_score(y[test], p.mean(1)))
    assert sorted(all_test) == list(range(40))
    dump(
        run / "result.json",
        {
            "fold_auc": summary,
            "mean_auc": np.mean(summary),
            "unique_test_trials": len(set(all_test)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    with recording(
        "moabb",
        {
            "seed": 404,
            "task": "valence",
            "subject": "s01",
            "C": 0.1,
            "commit": subprocess.check_output(
                ["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
    ) as out:
        main(args.repo, out)
