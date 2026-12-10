"""Test EEG discrimination of participant × stimulus interactions after double holdout."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from src.tasks.emotion.dataset.deap_features import extract_features
from src.tasks.emotion.models.deap_conditional import difference, fit_trial_logit, quartets
from tools.emotion.deap_diagnostic_run import dump, recording

CONFIG = Path("configs/emotion/deap_conditional.yaml")
BENCHMARK = Path("configs/emotion/deap.yaml")
FEATURES = ("de_full", "psd_full", "psd_pre3", "psd_post3")
OUTPUT = Path("runs/exp-005")


def extract_trial_views(cache, subjects, videos):
    cfg = yaml.safe_load(BENCHMARK.read_text())["dataset"]
    fs = cfg["sfreq"]
    bands = cfg["bands_hz"]
    output = np.empty((len(FEATURES), subjects, videos, 32 * len(bands)), dtype=np.float64)
    for s, v in product(range(subjects), range(videos)):
        raw = cache.x[s, v]
        corrected = correct_trial(raw, fs, cfg["baseline"])
        for f, (kind, wave) in enumerate(
            (
                ("de", corrected),
                ("psd", corrected),
                ("psd", raw[:, : 3 * fs]),
                ("psd", raw[:, 3 * fs : 6 * fs]),
            )
        ):
            features = extract_features(wave, kind, fs, bands, fs, fs)
            output[f, s, v] = features.reshape(len(features), -1).mean(0, dtype=np.float64)
    if not np.isfinite(output).all():
        raise ArithmeticError("Non-finite EEG features")
    return output


def folds(subjects, videos, cfg):
    rng = np.random.default_rng(cfg["split_seed"])
    subject_groups = np.array_split(rng.permutation(subjects), cfg["subject_folds"])
    video_groups = np.array_split(rng.permutation(videos), cfg["video_folds"])
    if cfg.get("site_holdout"):
        if subjects != 32:
            raise ValueError("The DEAP site holdout requires all 32 participants")
        subject_groups = [np.arange(22), np.arange(22, 32)]
    for cell, (s, v) in enumerate(product(subject_groups, video_groups)):
        yield cell, np.setdiff1d(np.arange(subjects), s), np.setdiff1d(np.arange(videos), v), s, v


def predict(features, labels, cfg, out, *, feature_names=FEATURES):
    subject_count, video_count = labels.shape[:2]
    rows = []
    keyed_folds = []
    parameters = {}
    coverage = np.zeros((subject_count, video_count), dtype=int)
    for cell, tr_s, tr_v, te_s, te_v in folds(subject_count, video_count, cfg):
        keyed_folds.append(
            {
                "cell": cell,
                "train_subject": tr_s.tolist(),
                "train_video": tr_v.tolist(),
                "test_subject": te_s.tolist(),
                "test_video": te_v.tolist(),
            }
        )
        coverage[np.ix_(te_s, te_v)] += 1
        for task, task_idx in TASK_TO_INDEX.items():
            fit_y = labels[tr_s[:, None], tr_v, task_idx]
            test_y = labels[te_s[:, None], te_v, task_idx]
            fit_index, fit_diag = quartets(fit_y)
            test_index, test_diag = quartets(test_y)
            if not len(test_index):
                continue
            block = pd.DataFrame(
                {
                    "task": task,
                    "cell": cell,
                    "main_diagonal": test_diag,
                    "s0": te_s[test_index[:, 0]],
                    "s1": te_s[test_index[:, 1]],
                    "v0": te_v[test_index[:, 2]],
                    "v1": te_v[test_index[:, 3]],
                }
            )
            for name, x in zip(feature_names, features, strict=True):
                train = x[tr_s[:, None], tr_v]
                test = x[te_s[:, None], te_v]
                d = train.shape[-1]
                scale = StandardScaler().fit(train.reshape(-1, d))
                train = scale.transform(train.reshape(-1, d)).reshape(train.shape)
                test = scale.transform(test.reshape(-1, d)).reshape(test.shape)
                if not len(fit_index) or len(np.unique(fit_diag)) != 2:
                    raise ValueError("The training rectangle lacks both conditional labels")
                for objective, design, target, intercept in (
                    ("pointwise", train.reshape(-1, d), fit_y.ravel(), True),
                    ("conditional", difference(train, fit_index), fit_diag, False),
                ):
                    weight, offset = fit_trial_logit(
                        design, target, cfg["ridge"], intercept=intercept
                    )
                    block[f"{name}_{objective}"] = np.einsum(
                        "ij,j->i", difference(test, test_index), weight
                    )
                    coefficient = weight / scale.scale_
                    parameters[f"{cell}_{task}_{name}_{objective}"] = np.r_[
                        coefficient, offset - np.sum(coefficient * scale.mean_)
                    ]
            rows.append(block)
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    dump(out / "splits.json", keyed_folds)
    np.savez_compressed(out / "linear_models.npz", **parameters)
    return pd.concat(rows, ignore_index=True)


def two_way_draws(frame, endpoints, subject_weights, video_weights):
    s0, s1, v0, v1 = frame[["s0", "s1", "v0", "v1"]].to_numpy().T
    batches = []
    for i in range(0, len(subject_weights), 256):
        s, v = subject_weights[i : i + 256], video_weights[i : i + 256]
        weights = s[:, s0] * s[:, s1] * v[:, v0] * v[:, v1]
        totals = weights.sum(axis=1)
        valid = totals > 0
        batch = np.einsum("bi,ij->bj", weights[valid], endpoints) / totals[valid, None]
        batches.append(batch)
    return np.concatenate(batches)


def summarize(rows, subjects, videos, cfg, out, *, feature_names=FEATURES, compare_features=False):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    size = cfg["bootstrap_draws"]
    subjects_drawn = rng.multinomial(subjects, np.full(subjects, 1 / subjects), size=size)
    videos_drawn = rng.multinomial(videos, np.full(videos, 1 / videos), size=size)
    summaries, blocks = [], []
    for task, frame in rows.groupby("task"):
        labels = frame["main_diagonal"].to_numpy()
        columns = [
            f"{feature}_{objective}"
            for feature in feature_names
            for objective in ("pointwise", "conditional")
        ]
        margin = (2 * labels - 1)[:, None] * frame[columns].to_numpy()
        gain = np.log(2) - np.logaddexp(0, -margin)
        accuracy = np.where(margin == 0, 0.5, margin > 0)
        pair_gain = gain[:, 1::2] - gain[:, ::2]
        endpoints = np.column_stack([gain, pair_gain])
        endpoint_names = columns + [f"{f}_conditional_minus_pointwise" for f in feature_names]
        if compare_features:
            first, second = feature_names
            endpoints = np.column_stack([endpoints, gain[:, :2] - gain[:, 2:]])
            endpoint_names += [
                f"{first}_minus_{second}_{obj}" for obj in ("pointwise", "conditional")
            ]
        draws = two_way_draws(frame, endpoints, subjects_drawn, videos_drawn)
        for i, name in enumerate(endpoint_names):
            lo, hi = np.quantile(draws[:, i], [0.025, 0.975])
            joint_lo, joint_hi = np.quantile(draws[:, i], [0.0125, 0.9875])
            summaries.append(
                {
                    "task": task,
                    "model": name,
                    "n_quartets": len(frame),
                    "n_test_rectangles": frame["cell"].nunique(),
                    "mean_log_gain": endpoints[:, i].mean(),
                    "conditional_accuracy": accuracy[:, i].mean() if i < len(columns) else None,
                    "lo95": lo,
                    "hi95": hi,
                    "lo975": joint_lo,
                    "hi975": joint_hi,
                    "valid_draws": len(draws),
                }
            )
            for cell in frame["cell"].unique():
                in_cell = frame["cell"].to_numpy() == cell
                blocks.append(
                    {
                        "task": task,
                        "model": name,
                        "cell": cell,
                        "n_quartets": in_cell.sum(),
                        "mean_log_gain": endpoints[in_cell, i].mean(),
                    }
                )
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(blocks).to_csv(out / "rectangles.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--site-holdout", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    if args.site_holdout:
        cfg.update(site_holdout=True, subject_folds=2)
    cache = load_deap_cache()
    subjects, videos = cache.y.shape[:2]
    if args.smoke:
        subjects, videos = 12, 16
        cfg.update(subject_folds=2, video_folds=2, bootstrap_draws=199)
    params = dict(
        cfg, smoke=args.smoke, config_sha256=sha256(CONFIG), subjects=subjects, videos=videos
    )
    with recording("conditional-eeg", params, output_root=OUTPUT) as out:
        features = extract_trial_views(cache, subjects, videos)
        rows = predict(features, (cache.y[:subjects, :videos] > 5).astype(int), cfg, out)
        rows.to_csv(out / "quartet_predictions.csv.gz", index=False)
        summarize(rows, subjects, videos, cfg, out)
        print(f"Scored {len(rows)} checkerboard quartets across both tasks.")


if __name__ == "__main__":
    main()
