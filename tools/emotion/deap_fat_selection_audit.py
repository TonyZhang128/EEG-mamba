"""Measure test-set checkpoint optimism on archived FAT trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from tools.emotion.deap_diagnostic_run import load, recording

KEY = ["subject", "fold"]


def replay(test_run, train_only_run, out):
    test_config = load(test_run / "config.json")
    train_config = load(train_only_run / "config.json")
    if (test_config["normalize"], test_config["selection"]) != ("combined", "test"):
        raise ValueError("Expected the combined-normalization, test-selected trajectory")
    if (train_config["normalize"], train_config["selection"]) != ("train", "last"):
        raise ValueError("Expected the train-only-normalization, final-epoch reference")
    if test_config["stop_patience"] or train_config["stop_patience"]:
        raise ValueError("Early stopping would change the optimization trajectories")
    changed_keys = {"run_id", "normalize", "selection"}
    if {k: v for k, v in test_config.items() if k not in changed_keys} != {
        k: v for k, v in train_config.items() if k not in changed_keys
    }:
        raise ValueError("Training configurations differ outside the intended factors")
    for filename in ("data.json", "splits.json"):
        if load(test_run / filename) != load(train_only_run / filename):
            raise ValueError(f"Unmatched {filename}")
    history = pd.read_csv(test_run / "history.csv").sort_values(KEY + ["epoch"])
    group = history.groupby(KEY)
    expected_epochs = list(range(1, test_config["epochs"] + 1))
    if not group["epoch"].agg(list).map(lambda values: values == expected_epochs).all():
        raise ValueError("Incomplete trajectories")
    accuracy = "probe_window_accuracy"
    trial_f1 = "probe_trial_macro_f1"
    recorded = ["window_accuracy", "trial_macro_f1"]
    selected = history.loc[group[accuracy].idxmax()].set_index(KEY)
    final = group.tail(1).set_index(KEY)
    ref_selected = pd.read_csv(test_run / "per_fold.csv").set_index(KEY).sort_index()
    ref_final = pd.read_csv(train_only_run / "per_fold.csv").set_index(KEY).sort_index()
    for frame in (selected, final, ref_final):
        pd.testing.assert_index_equal(ref_selected.index, frame.index)
    np.testing.assert_array_equal(selected["epoch"], ref_selected["selected_epoch"])
    np.testing.assert_allclose(selected[[accuracy, trial_f1]], ref_selected[recorded], rtol=0)
    scores = pd.concat(
        {
            "combined_test_selected": ref_selected[recorded],
            "combined_final": final[[accuracy, trial_f1]].set_axis(recorded, axis=1),
            "train_final": ref_final[recorded],
        },
        axis=1,
    )
    scores.to_csv(out / "per_subject.csv")
    means = scores.mean().unstack()
    means.loc["selection_delta"] = means.loc["combined_test_selected"] - means.loc["combined_final"]
    means.loc["normalization_delta_at_final"] = (
        means.loc["combined_final"] - means.loc["train_final"]
    )
    means.to_csv(out / "summary.csv")
    pd.DataFrame(
        [
            {"run_id": run.name, "file": name, "sha256": sha256(run / name)}
            for run in (test_run, train_only_run)
            for name in ("config.json", "data.json", "history.csv", "per_fold.csv", "splits.json")
        ]
    ).to_csv(out / "inputs.csv", index=False)
    print(means.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test_run", type=Path)
    parser.add_argument("train_only_run", type=Path)
    args = parser.parse_args()
    with recording(
        "fat-selection-audit",
        {
            "test_run": str(args.test_run),
            "train_only_run": str(args.train_only_run),
        },
    ) as out:
        replay(args.test_run, args.train_only_run, out)
