"""Bounded single-core replay of the pinned LibEER cross-subject SVM on MATLAB inputs."""

import argparse
import importlib.util
import multiprocessing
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
from threadpoolctl import threadpool_limits

from tools.emotion.deap_diagnostic_run import dump, recording
from tools.emotion.deap_libeer_parity import COMMIT


def fit_task(repo, out, feature_path, labels, split):
    sys.path.insert(0, str(repo / "LibEER"))
    from data_utils.split import index_to_data
    from utils.metric import Metric

    spec = importlib.util.spec_from_file_location("libeer_svm", repo / "LibEER/models/SVM.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.SVM(32, 5, 2).svc
    features = np.load(feature_path, mmap_mode="r").reshape(32, 2400, 160)
    ys = np.repeat(labels, 60, axis=1)
    tr, te, va = (split[k][0] for k in ("train", "test", "val"))
    a, y, _, _, b, test_y = index_to_data(features, ys, tr, te, va)
    tic = time.monotonic()
    with threadpool_limits(1):
        model.fit(a, y)
        pred = model.predict(b)
    joblib.dump(model, out / "model.joblib", compress=2)
    ids = [f"s{s + 1:02}" for s in te]
    w = pd.DataFrame(
        {
            "subject": np.repeat(ids, 2400),
            "trial_index": np.tile(np.repeat(np.arange(40), 60), len(te)),
            "window_index": np.tile(np.arange(60), 40 * len(te)),
            "label": test_y,
            "prediction": pred,
        }
    )
    w.to_csv(out / "window_predictions.csv.gz", index=False)
    t = (
        w.groupby(["subject", "trial_index"])
        .agg(label=("label", "first"), positive_vote=("prediction", "mean"))
        .reset_index()
    )
    t["prediction"] = (t.positive_vote >= 0.5).astype(int)
    t.to_csv(out / "trial_predictions.csv", index=False)
    metric = Metric(["acc", "macro-f1"])
    metric.update(pred, test_y)
    metric.value()
    subject = [
        {
            "subject": s,
            "accuracy": accuracy_score(g.label, g.prediction),
            "macro_f1": f1_score(g.label, g.prediction, average="macro", labels=[0, 1]),
        }
        for s, g in w.groupby("subject")
    ]
    dump(
        out / "result.json",
        {
            "pooled_window": metric.values,
            "per_subject_window": subject,
            "seconds": time.monotonic() - tic,
        },
    )


def main(repo, out):
    if (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        != COMMIT
    ):
        raise ValueError("Wrong upstream commit")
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
    sys.path.insert(0, str(repo / "LibEER"))
    from config.setting import deap_sub_independent_train_val_test_setting
    from data_utils import preprocess as up
    from data_utils.split import get_split_index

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
    setting = deap_sub_independent_train_val_test_setting(args)
    dump(out / "preset.json", vars(setting))
    # Keep the derived feature artifact in the local, git-ignored Run for independent verification.
    path = (out / "de_lds.npy").resolve()
    bank = np.lib.format.open_memmap(path, mode="w+", dtype="f8", shape=(32, 40, 60, 160))
    ys = []
    for i in range(32):
        mat = loadmat(Path("data/deapdata") / f"s{i + 1:02}.mat")
        wave = mat["data"][:, :32].reshape(40, 32, 63, 128)
        data = (wave[:, :, 3:] - wave[:, :, :3].mean(2, keepdims=True)).reshape(40, 32, 7680)
        f, _ = up.preprocess(
            [[list(data)]],
            None,
            128,
            setting.pass_band,
            None,
            1,
            0,
            feature_type="de_lds",
            eog_clean=setting.eog_clean,
        )
        bank[i] = np.asarray(f[0][0]).reshape(40, 60, 160)
        ys.append(mat["labels"])
    bank.flush()
    random.seed(2024)
    split = get_split_index(bank, ys, setting)
    statuses = {}
    for j, task in enumerate(["valence", "arousal"]):
        target = out / task
        target.mkdir()
        dump(
            target / "splits.json", {k: [[f"s{i + 1:02}" for i in v[0]]] for k, v in split.items()}
        )
        y = (np.array(ys)[:, :, j] > 5).astype(int)
        p = multiprocessing.get_context("spawn").Process(
            target=fit_task, args=(repo, target, path, y, split)
        )
        p.start()
        p.join(120)
        if p.is_alive():
            p.terminate()
            p.join()
            statuses[task] = "budget_timeout_120_seconds"
        else:
            statuses[task] = "completed" if p.exitcode == 0 else f"failed_exit_{p.exitcode}"
        dump(out / "task_status.json", statuses)
    if set(statuses.values()) != {"completed"}:
        raise RuntimeError(str(statuses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    with (
        recording(
            "libeer-cross",
            {
                "commit": COMMIT,
                "seed": 2024,
                "timeout_per_task_seconds": 120,
                "tolerance_abs": 0.01,
                "device": "cpu",
                "threads": 1,
            },
        ) as out,
        threadpool_limits(1),
    ):
        main(args.repo.resolve(), out)
