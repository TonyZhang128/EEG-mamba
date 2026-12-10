"""Run pinned LibEER components on the MATLAB release, with an explicit format adapter."""

import argparse
import importlib.util
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from src.tasks.emotion.dataset.deap_features import extract_features
from src.tasks.emotion.training.deap_classical import classifier, probabilities
from tools.emotion.deap_diagnostic_run import dump, load, recording, references

COMMIT = "dddff9776dbdae21195fe320dff0a5ba61628a18"
BANDS = [[0.5, 4], [4, 8], [8, 14], [14, 30], [30, 50]]


def evaluate(out, name, s, split, x, y, official_svm):
    train, test = split["train"][0], split["test"][0]
    a, b = x[train], x[test]
    yy = y[train]
    if name.startswith("paper") or name == "model":
        model = official_svm(32, 5, 2).svc
        model.fit(a.reshape(-1, 160), np.repeat(yy, a.shape[1]))
        raw = b.reshape(-1, 160)
        votes = model.predict(raw).reshape(len(b), -1)
        margin = model.decision_function(raw)
        score = votes
        kind = "positive_vote"
        obj = model
    else:
        scale = StandardScaler().fit(a.reshape(-1, 160))
        model = classifier("lr", 0.1, 42).fit(scale.transform(a.mean(1)), yy)
        score = probabilities(model, scale, b)
        votes = score >= 0.5
        margin = np.full(score.size, np.nan)
        kind = "prob_high"
        obj = model, scale
    target = out / name / s
    target.mkdir(parents=True)
    joblib.dump(obj, target / "model.joblib", compress=1)
    dump(target / "splits.json", split)
    labels = y[test]
    rows = pd.DataFrame(
        {
            "subject": s,
            "trial_index": np.repeat(test, 60),
            "window": np.tile(np.arange(60), len(b)),
            "label": np.repeat(labels, 60),
            "prediction": votes.ravel().astype(int),
            kind: score.ravel(),
            "margin": margin,
        }
    )
    rows.to_csv(target / "window_predictions.csv.gz", index=False)
    trial_score = score.mean(1)
    pd.DataFrame(
        {
            "subject": s,
            "trial_index": test,
            "label": labels,
            kind: trial_score,
            "prediction": (trial_score >= 0.5).astype(int),
        }
    ).to_csv(target / "trial_predictions.csv", index=False)
    return {
        "stage": name,
        "subject": s,
        "window_acc": accuracy_score(rows.label, rows.prediction),
        "window_f1": f1_score(rows.label, rows.prediction, average="macro"),
        "trial_f1": f1_score(
            labels, trial_score >= 0.5, average="macro", labels=[0, 1], zero_division=0
        ),
    }


def main(repo, out):
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if (
        head != COMMIT
        or subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"]
        ).strip()
    ):
        raise ValueError("Expected clean pinned LibEER checkout")
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "archive",
            "-o",
            str((out / "upstream.tar.gz").resolve()),
            COMMIT,
            "LICENSE",
            "LibEER",
        ],
        check=True,
    )
    sys.path.insert(0, str(repo.resolve() / "LibEER"))
    from config.setting import deap_sub_dependent_train_val_test_setting
    from data_utils import preprocess as upstream
    from data_utils.split import get_split_index

    # Import just SVM.py; the upstream package registry eagerly imports unrelated graph models.
    spec = importlib.util.spec_from_file_location("libeer_svm", repo / "LibEER/models/SVM.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    SVM = module.SVM

    args = SimpleNamespace(
        dataset="deap",
        dataset_path="data/deapdata",
        low_pass=0.3,
        high_pass=50,
        time_window=1,
        overlap=0,
        sample_length=1,
        stride=1,
        seed=2024,
        feature_type="de_lds",
        only_seg=False,
        normalize=True,
        sessions=None,
        pr=None,
        sr=None,
        onehot=True,
        bounds=[5, 5],
        label_used=["valence"],
    )
    setting = deap_sub_dependent_train_val_test_setting(args)
    dump(out / "preset.json", vars(setting))
    cache = load_deap_cache()
    archived = next(
        load(d / "splits.json")
        for d, v in references()
        if (v["experiment"], v["protocol"], v["task"], v["seed"])
        == ("eegnet", "subject-dependent", "valence", 42)
    )
    results, parity = [], []
    for i, s in enumerate(cache.subject_ids):
        tic = time.monotonic()
        mat = loadmat(Path("data/deapdata") / f"{s}.mat")
        # Same phase correction and precision as read_deap_preprocessed; only the file reader changes.
        raw = mat["data"][:, :32].reshape(40, 32, 63, 128)
        data = (raw[:, :, 3:] - raw[:, :, :3].mean(2, keepdims=True)).reshape(40, 32, 7680)
        featured, _ = upstream.preprocess(
            [[list(data)]],
            None,
            128,
            setting.pass_band,
            None,
            1,
            0,
            feature_type=setting.feature_type,
            eog_clean=setting.eog_clean,
        )
        fx = np.asarray(featured[0][0]).reshape(40, 60, 160)
        for task, j in [("valence", 0), ("arousal", 1)]:
            _, label, _ = upstream.label_process(
                featured, [[list(mat["labels"])]], [5, 5], True, [task]
            )
            official_y = label[0][0]
            y = mat["labels"][:, j] > 5
            np.testing.assert_array_equal(
                np.argmax(official_y, axis=-1), np.tile(y[:, None], (1, 60))
            )
            # svm_train.main calls setup_seed before the outer loop and inside every split.
            random.seed(2024)
            spl = get_split_index(featured[0][0], official_y, setting)
            results.append(evaluate(out, "paper_" + task, s, spl, fx, y.astype(int), SVM))
        if i < 4:
            y = (mat["labels"][:, 0] > 5).astype(int)
            random.seed(42)
            own = {
                ("val" if k == "validation" else k): [[r["trial_index"] for r in rows]]
                for k, rows in archived[s].items()
            }
            spl = get_split_index(data, [[v] for v in y], setting)
            cdata = np.stack([correct_trial(x, 128, "libeer") for x in cache.x[i]])

            def project_features(waves):
                return np.stack(
                    [extract_features(x, "de_lds", 128, BANDS, 128, 128) for x in waves]
                ).reshape(40, 60, 160)

            ours = project_features(cdata)
            high_precision = project_features(data)
            a = upstream.lds(upstream.de_extraction(data[0], 128, None, 1, 0)).reshape(60, 160)
            psd = upstream.psd_extraction(data[0], 128, None, 1, 0).reshape(60, 160)
            local_psd = extract_features(data[0], "psd", 128, BANDS, 128, 128).reshape(60, 160)
            parity.append(
                {
                    "subject": s,
                    "raw_max_abs": float(np.max(np.abs(data - cdata))),
                    "de_lds_no_extra_filter_max_abs": float(np.max(np.abs(a - high_precision[0]))),
                    "psd_default_band_mae": float(np.abs(psd - local_psd).mean()),
                    "overlap_test": len(set(own["test"][0]) & set(spl["test"][0])),
                }
            )
            for name, partition, bank in [
                ("archive", own, ours),
                ("data", own, high_precision),
                ("split", spl, high_precision),
                ("feature", spl, fx),
                ("model", spl, fx),
            ]:
                results.append(evaluate(out, name, s, partition, bank, y, SVM))
        print(s, time.monotonic() - tic, flush=True)
        pd.DataFrame(results).to_csv(out / "results.csv", index=False)
        dump(out / "numeric_parity.json", parity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    with (
        recording(
            "libeer",
            {
                "commit": COMMIT,
                "paper_seed": 2024,
                "parity_seed": 42,
                "tolerance_abs": 0.01,
                "reference": "Table V, SVM, window macro-F1 and accuracy",
                "device": "cpu",
            },
        ) as out,
        threadpool_limits(1),
    ):
        main(args.repo, out)
