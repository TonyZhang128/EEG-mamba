"""LibEER RBF-SVM with archived BP-001 features, training standardization and partitions."""

import argparse
import importlib.util
import shutil
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from scripts.emotion.evaluate_deap_baselines import analyze, macro
from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from tools.emotion.deap_diagnostic_data import feature_bank, frames
from tools.emotion.deap_diagnostic_run import dump, indices, load, recording, references
from tools.emotion.deap_libeer_parity import COMMIT


def normalized_windows(bank, rows, mean, std):
    z = np.stack([bank[idx] for idx in indices(rows)])
    return ((z - mean) / std).reshape(-1, 160)


def main(repo, statistics, out, previous=None):
    if (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        != COMMIT
    ):
        raise ValueError("Wrong LibEER version")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "-o",
            str((out / "upstream.tar.gz").resolve()),
            COMMIT,
            "LibEER/models/SVM.py",
            "LICENSE",
        ],
        check=True,
    )
    sys.path.insert(0, str(repo / "LibEER"))
    spec = importlib.util.spec_from_file_location("official_svm", repo / "LibEER/models/SVM.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bank = feature_bank(load_deap_cache(), range(32), ["de_lds"])["de_lds"]
    subjects = []
    if previous:
        assert load(previous / "config.json")["stage"] == "matched-svm"
        assert load(previous / "status.json")["status"] == "completed"
        assert load(previous / "data.json") == load(out / "data.json")
        for rel, digest in load(previous / "sha256.json").items():
            assert sha256(previous / rel) == digest
        dump(
            out / "previous.json",
            {"run": str(previous), "manifest_sha256": sha256(previous / "sha256.json")},
        )
    for d, s in references():
        if s["experiment"] != "dgcnn_de_lds":
            continue
        target = out / f"{s['protocol']}_{s['task']}_{s['seed']}"
        if previous and (previous / target.name / "trial_predictions.csv").is_file():
            assert sha256(previous / target.name / "splits.json") == s["split_sha256"]
            df = pd.read_csv(previous / target.name / "trial_predictions.csv")
        else:
            target.mkdir()
            shutil.copy(d / "splits.json", target / "splits.json")
            assert (
                s["data_sha256"] == load(out / "data.json")
                and sha256(target / "splits.json") == s["split_sha256"]
            )
            all_trials, all_windows = [], []
            for unit, parts in load(d / "splits.json").items():
                tic = time.monotonic()
                local = target / unit
                local.mkdir()
                statsfile = d / unit / "standardizer.npz"
                shutil.copy(statsfile, local / statsfile.name)
                with np.load(statsfile) as normalizer:
                    mean, std = normalizer["mean"].reshape(-1), normalizer["std"].reshape(-1)

                model = module.SVM(32, 5, 2).svc
                y = np.repeat([r["label"] for r in parts["train"]], 60)
                model.fit(normalized_windows(bank, parts["train"], mean, std), y)
                margin = model.decision_function(
                    normalized_windows(bank, parts["test"], mean, std)
                ).reshape(-1, 60)
                # SVC(probability=False) exposes a signed margin. Keep its native votes and
                # a prespecified logistic link for BP's continuous window aggregation.
                w, t = frames(parts["test"], expit(margin), "libeer_svm_de_lds")
                w["margin"] = margin.ravel()
                t["positive_vote"] = (margin >= 0).mean(axis=1)
                all_trials.append(t)
                all_windows.append(w)
                joblib.dump(model, local / "model.joblib", compress=1)
                print(target.name, unit, round(time.monotonic() - tic, 2))
            df = pd.concat(all_trials)
            df.to_csv(target / "trial_predictions.csv", index=False)
            pd.concat(all_windows).to_csv(target / "window_predictions.csv.gz", index=False)
        for subject, g in df.groupby("subject"):
            cm = np.bincount(2 * g.label + g.prediction, minlength=4)
            subjects.append(
                dict(
                    protocol=s["protocol"],
                    task=s["task"],
                    seed=s["seed"],
                    subject=subject,
                    model="libeer_svm_de_lds",
                    **dict(zip(("tn", "fp", "fn", "tp"), cm)),
                    macro_f1=macro(cm),
                    brier=np.mean((g.label - g.prob_high) ** 2),
                )
            )
    new = pd.DataFrame(subjects)
    old = pd.read_csv(statistics / "per_subject_seed.csv")
    assert new.groupby(["protocol", "task"]).seed.nunique().eq(5).all()
    frame = pd.concat([old, new])
    frame.to_csv(out / "per_subject_seed.csv", index=False)
    analyze(frame, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    with (
        recording(
            "matched-svm",
            {
                "within_seeds": list(range(42, 47)),
                "cross_seeds": list(range(42, 47)),
                "threads": 1,
                "commit": COMMIT,
                "link": "expit(margin), native hard votes also saved",
                "normalizer": "verbatim EXP-001 DGCNN DE-LDS training statistics",
            },
        ) as out,
        threadpool_limits(1),
    ):
        main(args.repo.resolve(), args.statistics, out, args.previous)
