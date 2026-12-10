"""Fit and archive the matched DEAP classical baseline suite."""

import argparse
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.training.deap_classical import fit_model, probabilities
from tools.emotion.deap_diagnostic_data import feature_bank, frames
from tools.emotion.deap_diagnostic_run import dump, indices, load, recording, references


def evaluate_unit(unit, banks, seed, directory, stats_dirs, config):
    train, test = unit["train"], unit["test"]
    subjects = np.array([r["subject"] for r in train])
    labels = np.array([r["label"] for r in train])
    ws, ts = [], []
    directory.mkdir(parents=True)
    selection = {}
    for name in config["models"]:
        y = labels.copy()
        if name.startswith("shuffle"):
            rng = np.random.default_rng(seed)
            for s in np.unique(subjects):
                y[subjects == s] = rng.permutation(y[subjects == s])
        if name == "majority":
            activation = np.full((len(test), 60), y.mean())
        else:
            kind = "psd" if name.startswith("psd") else "de"
            bank = banks[kind]
            x = np.stack([bank[idx] for idx in indices(train)])
            x_test = np.stack([bank[idx] for idx in indices(test)])
            archived = stats_dirs[kind] / directory.name / "standardizer.npz"
            local_stats = directory / f"{kind}_standardizer.npz"
            if not local_stats.exists():
                shutil.copyfile(archived, local_stats)
            model, scale, sel = fit_model(
                name, x, y, subjects, seed, config["C"], config["cv"], local_stats
            )
            sel["archived_normalizer_sha256"] = sha256(local_stats)
            sel["train_labels"] = y.tolist()
            selection[name] = sel
            joblib.dump((model, scale), directory / f"{name}.joblib", compress=2)
            activation = probabilities(model, scale, x_test)
        w, t = frames(test, activation, name)
        ws.append(w)
        ts.append(t)
    dump(directory / "selection.json", selection)
    return pd.concat(ws), pd.concat(ts)


def main(run, pilot, config):
    cache = load_deap_cache()
    archives = {
        (s["protocol"], s["task"], s["seed"], s["input"]): d
        for d, s in references()
        if s["experiment"] in ("dgcnn_de", "dgcnn_psd")
    }
    selected = [
        (p, s)
        for p, s in references()
        if s["experiment"] == "eegnet"
        and (
            not pilot
            or (s["protocol"] == "subject-dependent" and s["seed"] == 42 and s["task"] == "valence")
        )
    ]
    tic = time.monotonic()
    banks = feature_bank(cache, range(1 if pilot else 32), ("de", "psd"))
    print("feature_seconds", time.monotonic() - tic)
    for d, s in selected:
        target = run / f"{s['protocol']}_{s['task']}_{s['seed']}"
        target.mkdir()
        shutil.copyfile(d / "splits.json", target / "splits.json")
        assert sha256(target / "splits.json") == s["split_sha256"] and s["data_sha256"] == load(
            run / "data.json"
        )
        windows, trials = [], []
        for unit, rows in load(target / "splits.json").items():
            if pilot and unit != "s01":
                continue
            stats_dirs = {
                k: archives[s["protocol"], s["task"], s["seed"], k] for k in ("de", "psd")
            }
            w, t = evaluate_unit(rows, banks, s["seed"], target / unit, stats_dirs, config)
            windows.append(w)
            trials.append(t)
        pd.concat(windows).to_csv(target / "window_predictions.csv.gz", index=False)
        pd.concat(trials).to_csv(target / "trial_predictions.csv", index=False)
        print(target.name, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/emotion/deap_classical.yaml"))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    with (
        recording(
            "classic-pilot" if args.pilot else "classic",
            {
                "pilot": args.pilot,
                **config,
                "config_sha256": sha256(args.config),
                "threads": 1,
                "seeds": [42] if args.pilot else list(range(42, 47)),
            },
        ) as out,
        threadpool_limits(limits=1),
    ):
        main(out, args.pilot, config)
