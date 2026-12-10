"""Nested calibration of fixed outer conditional predictions, with neither test axis reused."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq
from scipy.special import expit

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.models.deap_conditional import difference, quartets
from tools.emotion.deap_conditional_controls import loss, scores
from tools.emotion.deap_conditional_eeg import CONFIG, OUTPUT, extract_trial_views, two_way_draws
from tools.emotion.deap_conditional_peripheral import read_trials
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify

SEED = 20261206


def shrinkage(logits, labels):
    margin = (2 * labels - 1) * logits

    def slope(a):
        return -np.mean(margin * expit(-a * margin))

    if slope(0) >= 0:
        return 0.0
    if slope(1) <= 0:
        return 1.0
    return brentq(slope, 0, 1)


def inner_logits(features, labels, subject_ids, video_ids, cell, ridge):
    rng = np.random.default_rng(SEED + cell)
    subject_groups = np.array_split(rng.permutation(subject_ids), 2)
    video_groups = np.array_split(rng.permutation(video_ids), 2)
    predicted, truth = [], []
    for s, v in product(range(2), repeat=2):
        te_s, te_v = subject_groups[s], video_groups[v]
        tr_s, tr_v = subject_groups[1 - s], video_groups[1 - v]
        train = features[tr_s[:, None], tr_v]
        test = features[te_s[:, None], te_v]
        y_fit = labels[tr_s[:, None], tr_v]
        y_test = labels[te_s[:, None], te_v]
        idx, diag = quartets(y_test)
        if len(diag):
            logits = scores(train, test, y_fit, ridge, conditional=True)
            predicted.append(difference(logits, idx))
            truth.append(diag)
    return np.concatenate(predicted), np.concatenate(truth)


def calibrate(views, data, partitions, cfg, labels, out):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n_s, n_v = labels.shape[:2]
    n = cfg["bootstrap_draws"]
    sr = rng.multinomial(n_s, np.full(n_s, 1 / n_s), size=n)
    vr = rng.multinomial(n_v, np.full(n_v, 1 / n_v), size=n)
    all_scales, all_summaries, all_predictions = [], [], []
    for name, (view, fixed) in zip(views, data, strict=True):
        for task, dim in TASK_TO_INDEX.items():
            frame = fixed[fixed.task == task].copy()
            col = f"{name}_conditional"
            frame["feature"] = name
            frame["logit"] = frame[col]
            frame["scale"] = np.nan
            for part in partitions:
                cell = part["cell"]
                logits, target = inner_logits(
                    view,
                    labels[..., dim],
                    part["train_subject"],
                    part["train_video"],
                    cell,
                    cfg["ridge"],
                )
                alpha = shrinkage(logits, target)
                all_scales.append(
                    {
                        "feature": name,
                        "task": task,
                        "cell": cell,
                        "scale": alpha,
                        "inner_quartets": len(target),
                    }
                )
                frame.loc[frame.cell == cell, "scale"] = alpha
            if frame.scale.isna().any():
                raise ValueError("Some external predictions lack a training-fold scale")
            y = frame.main_diagonal.to_numpy()
            frame["calibrated_logit"] = frame.logit * frame.scale
            raw = np.log(2) - loss(frame.logit, y)
            calibrated = np.log(2) - loss(frame.calibrated_logit, y)
            margin = (2 * y - 1) * frame.logit.to_numpy()
            accuracy = np.where(margin == 0, 0.0, np.sign(margin) * 0.5)
            measures = np.column_stack([raw, calibrated, calibrated - raw, accuracy])
            draws = two_way_draws(frame, measures, sr, vr)
            for i, metric in enumerate(
                ("raw_gain", "calibrated_gain", "paired_delta", "directional_accuracy_minus_half")
            ):
                lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
                all_summaries.append(
                    {
                        "feature": name,
                        "task": task,
                        "measure": metric,
                        "n": len(frame),
                        "mean": measures[:, i].mean(),
                        "lo95": lo,
                        "hi95": hi,
                    }
                )
            cols = [
                "feature",
                "task",
                "cell",
                "s0",
                "s1",
                "v0",
                "v1",
                "main_diagonal",
                "logit",
                "scale",
                "calibrated_logit",
            ]
            all_predictions.append(frame[cols])
    pd.DataFrame(all_scales).to_csv(out / "scales.csv", index=False)
    pd.DataFrame(all_summaries).to_csv(out / "summary.csv", index=False)
    pd.concat(all_predictions).to_csv(out / "calibrated_predictions.csv.gz", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("spectral", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("peripheral", type=Path)
    args = parser.parse_args()
    input_runs = (args.spectral, args.frozen, args.peripheral)
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "conditional-calibration",
        {
            **cfg,
            "calibration_seed": SEED,
            "input_runs": [p.name for p in input_runs],
            "config_sha256": sha256(CONFIG),
        },
        output_root=OUTPUT,
    ) as out:
        fingerprints = {}
        for source in input_runs:
            verify(source)
            fingerprints[source.name] = sha256(source / "sha256.json")
        dump(out / "inputs.json", fingerprints)
        partitions = load(args.spectral / "splits.json")
        for source in input_runs[1:]:
            if load(source / "splits.json") != partitions:
                raise ValueError("Archive splits differ")
        spectral, mamba, peripheral = (
            pd.read_csv(p / "quartet_predictions.csv.gz") for p in input_runs
        )
        key = ["task", "cell", "s0", "s1", "v0", "v1", "main_diagonal"]
        for fixed in (mamba, peripheral):
            pd.testing.assert_frame_equal(spectral[key], fixed[key])
        cache = load_deap_cache()
        n_s, n_v = cache.y.shape[:2]
        de = extract_trial_views(cache, n_s, n_v)[0]
        with np.load(args.frozen / "embeddings.npz") as f:
            pretrained = f["eegmamba_pretrained"]
        peripheral_x, _ = read_trials(cache)
        ocular, autonomic = (
            part.reshape(n_s, n_v, -1) for part in np.split(peripheral_x, 2, axis=-2)
        )
        names = ("de_full", "eegmamba_pretrained", "ocular_muscular", "autonomic")
        data = [(de, spectral), (pretrained, mamba), (ocular, peripheral), (autonomic, peripheral)]
        calibrate(names, data, partitions, cfg, (cache.y > 5).astype(int), out)


if __name__ == "__main__":
    main()
