"""Run third-party split and inference controls. The window-mixed arm is deliberately leaky."""

import argparse
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from src.tasks.emotion.training.deap_classical import macro
from tools.emotion.deap_diagnostic_data import feature_bank
from tools.emotion.deap_diagnostic_run import dump, load, recording, references


def run_controls(torcheeg, author, out):
    for source in [torcheeg, author]:
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "archive",
                "-o",
                str((out / (source.name + ".tar.gz")).resolve()),
                "HEAD",
            ],
            check=True,
        )
    from torcheeg.model_selection import KFoldGroupbyTrial

    cache = load_deap_cache()
    bank = feature_bank(cache, range(4), ["de_lds"])["de_lds"]
    scores = []
    for i in range(4):
        s = cache.subject_ids[i]
        directory = out / s
        mixed = directory / "mixed"
        x = np.stack([bank[i, t] for t in range(40)]).reshape(2400, 160)
        rng = np.random.default_rng(42 + i)
        shuffled = rng.permutation(cache.y[i, :, 0] > 5).astype(int)
        ids = pd.DataFrame(
            {
                "subject_id": s,
                "trial_id": np.repeat(np.arange(40), 60),
                "window_id": np.tile(np.arange(60), 40),
                "shuffled_label": np.repeat(shuffled, 60),
            }
        )
        splitter = KFoldGroupbyTrial(
            n_splits=5, shuffle=True, random_state=42, split_path=str(mixed)
        )
        splitter.build(ids)
        y = ids.shuffled_label.to_numpy()
        ids.to_csv(directory / "labels.csv", index=False)
        for fold, (train, test) in enumerate(
            KFold(5, shuffle=True, random_state=42).split(shuffled)
        ):
            for arm in ["whole_trial", "mixed"]:
                if arm == "mixed":
                    tr, te = [
                        pd.read_csv(mixed / f"{p}_fold_{fold}.csv")["index"].to_numpy()
                        for p in ("train", "test")
                    ]
                else:
                    tr, te = [np.flatnonzero(ids.trial_id.isin(q)) for q in (train, test)]
                overlap = len(set(ids.trial_id.iloc[tr]) & set(ids.trial_id.iloc[te]))
                dest = directory / arm / str(fold)
                dest.mkdir(parents=True)
                scale = StandardScaler().fit(x[tr])
                model = KNeighborsClassifier(n_neighbors=1, algorithm="kd_tree").fit(
                    scale.transform(x[tr]), y[tr]
                )
                pred = model.predict(scale.transform(x[te]))
                w = ids.iloc[te].copy()
                w["prediction"] = pred
                w.to_csv(dest / "window_predictions.csv", index=False)
                t = w.groupby("trial_id").agg(
                    label=("shuffled_label", "first"), positive_vote=("prediction", "mean")
                )
                t["prediction"] = (t.positive_vote >= 0.5).astype(int)
                t.to_csv(dest / "trial_predictions.csv")
                dump(
                    dest / "splits.json",
                    {"train_window_rows": tr.tolist(), "test_window_rows": te.tolist()},
                )
                joblib.dump((model, scale), dest / "model.joblib", compress=1)
                scores.append(
                    {
                        "subject": s,
                        "arm": arm,
                        "fold": fold,
                        "shared_trial_count": overlap,
                        "window_acc": float((pred == y[te]).mean()),
                        "trial_f1": macro(t.label.values, t.prediction.values),
                    }
                )
    pd.DataFrame(scores).to_csv(out / "leakage.csv", index=False)

    sys.path.insert(0, str(author / "code"))
    from types import SimpleNamespace

    from networks import TSception
    from prepare_data_DEAP import PrepareData

    args = SimpleNamespace(
        data_path="data/deapdata", dataset="DEAP", label_type="V", graph_type="TS"
    )
    # Use the author's channel ordering and transplant an archived checkpoint into their network.
    prepare = PrepareData(args)
    model = TSception(2, (1, 28, 128), 128, 15, 15, 32, 0.5)
    d = next(
        d
        for d, s in references()
        if (s["protocol"], s["experiment"], s["task"], s["seed"])
        == ("subject-dependent", "tsception", "valence", 42)
    )
    s = "s01"
    params = torch.load(d / s / "model.pt", map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]
    mapping = {
        "temporal.0": "Tception1",
        "temporal.1": "Tception2",
        "temporal.2": "Tception3",
        "temporal_norm": "BN_t",
        "global_spatial": "Sception1",
        "hemispheres": "Sception2",
        "spatial_norm": "BN_s",
        "fusion": "fusion_layer",
        "fusion_norm": "BN_fusion",
        "classifier": "fc",
    }
    converted = {}
    for base, new in mapping.items():
        converted.update(
            {new + k[len(base) :]: v for k, v in params.items() if k.startswith(base + ".")}
        )
    model.load_state_dict(converted)
    model.eval()
    rows = load(d / "splits.json")[s]["test"]
    saved = np.load(d / s / "standardizer.npz")
    windows = []
    for row in rows:
        wave = (
            correct_trial(cache.x[0, row["trial_index"]], 128, "libeer")
            .reshape(32, 60, 128)
            .transpose(1, 0, 2)
        )
        windows.append(prepare.reorder_channel((wave - saved["mean"]) / saved["std"], "TS"))
    with torch.no_grad():
        probs = torch.cat(
            [
                model(x).softmax(1)[:, 1]
                for x in torch.from_numpy(np.concatenate(windows))[:, None].split(64)
            ]
        ).numpy()
    old = pd.read_csv(d / "window_predictions.csv")
    old = (
        old[old.subject == s]
        .set_index(["trial_index", "window_index"])
        .loc[[(r["trial_index"], w) for r in rows for w in range(60)]]
        .reset_index()
    )
    old["author_prob_high"] = probs
    old.to_csv(out / "tsception_windows.csv", index=False)
    old.groupby("trial_index").agg(
        label=("label", "first"), prob_high=("author_prob_high", "mean")
    ).to_csv(out / "tsception_trials.csv")
    dump(
        out / "tsception.json",
        {
            "run": d.name,
            "model_sha256": sha256(d / s / "model.pt"),
            "max_abs": float(np.max(np.abs(old.prob_high - probs))),
            "decision_mismatch": int(np.sum((probs >= 0.5) != old.prediction)),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("torcheeg", type=Path)
    parser.add_argument("tsception", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.torcheeg.resolve()))
    torch.set_num_threads(1)
    with recording(
        "external-controls",
        {
            "shuffle_seed_base": 42,
            "split_seed": 42,
            "folds": 5,
            "threads": 1,
            "commits": {
                p.name: subprocess.check_output(
                    ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
                ).strip()
                for p in [args.torcheeg, args.tsception]
            },
        },
    ) as out:
        run_controls(args.torcheeg.resolve(), args.tsception.resolve(), out)
