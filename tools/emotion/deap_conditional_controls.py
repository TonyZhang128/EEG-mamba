"""Matched training-size and behavioral controls for DEAP conditional evaluation."""


import numpy as np
import pandas as pd
import yaml
from scipy.special import logit
from sklearn.preprocessing import StandardScaler

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.models.deap_conditional import difference, fit_trial_logit, quartets
from tools.emotion.deap_conditional_eeg import (
    CONFIG,
    OUTPUT,
    extract_trial_views,
    folds,
    two_way_draws,
)
from tools.emotion.deap_diagnostic_run import dump, recording

REPLACEMENT_SEED = 20261204


def scores(train, test, labels, ridge, *, conditional=False):
    width = train.shape[-1]
    scale = StandardScaler().fit(train.reshape(-1, width))
    train = scale.transform(train.reshape(-1, width)).reshape(train.shape)
    design, target = train.reshape(-1, width), labels.ravel()
    if conditional:
        idx, target = quartets(labels)
        design = difference(train, idx)
    w, b = fit_trial_logit(design, target, ridge, intercept=not conditional)
    return (
        np.einsum("svd,d->sv", scale.transform(test.reshape(-1, width)).reshape(test.shape), w) + b
    )


def loss(logits, label):
    return np.logaddexp(0, -(2 * label - 1) * logits)


def evaluate(cache, features, cfg, out):
    subjects, videos = cache.y.shape[:2]
    labels = (cache.y > 5).astype(int)
    ratings = cache.y[..., [2, 3]]
    rng = np.random.default_rng(REPLACEMENT_SEED)
    trial_rows, conditional_rows, partitions = [], [], []
    for cell, train_s, cold_v, test_s, test_v in folds(subjects, videos, cfg):
        shared = np.sort(rng.choice(cold_v, len(cold_v) - len(test_v), replace=False))
        warm_v = np.sort(np.concatenate([shared, test_v]))
        partitions.append(
            {
                "cell": cell,
                "train_subjects": train_s.tolist(),
                "test_subjects": test_s.tolist(),
                "cold_videos": cold_v.tolist(),
                "warm_videos": warm_v.tolist(),
                "test_videos": test_v.tolist(),
            }
        )
        for task, i in TASK_TO_INDEX.items():
            cold_y = labels[train_s[:, None], cold_v, i]
            warm_y = labels[train_s[:, None], warm_v, i]
            test_y = labels[test_s[:, None], test_v, i]
            test_x = features[test_s[:, None], test_v]
            cold = scores(features[train_s[:, None], cold_v], test_x, cold_y, cfg["ridge"])
            warm = scores(features[train_s[:, None], warm_v], test_x, warm_y, cfg["ridge"])
            behavioral = scores(
                ratings[train_s[:, None], cold_v],
                ratings[test_s[:, None], test_v],
                cold_y,
                cfg["ridge"],
                conditional=True,
            )
            trial_by_video = labels[train_s[:, None], test_v, i].sum(axis=0)
            video_prior = logit((trial_by_video + 0.5) / (len(train_s) + 1))
            global_prior = logit((warm_y.sum() + 0.5) / (warm_y.size + 1))
            trial_rows.append(
                pd.DataFrame(
                    {
                        "task": task,
                        "cell": cell,
                        "s": np.repeat(test_s, len(test_v)),
                        "v": np.tile(test_v, len(test_s)),
                        "label": test_y.ravel(),
                        "cold_logit": cold.ravel(),
                        "warm_logit": warm.ravel(),
                        "video_logit": np.tile(video_prior, len(test_s)),
                        "global_logit": global_prior,
                    }
                )
            )
            index, diag = quartets(test_y)
            conditional_rows.append(
                pd.DataFrame(
                    {
                        "task": task,
                        "cell": cell,
                        "main_diagonal": diag,
                        "s0": test_s[index[:, 0]],
                        "s1": test_s[index[:, 1]],
                        "v0": test_v[index[:, 2]],
                        "v1": test_v[index[:, 3]],
                        "cold_logit": difference(cold, index),
                        "warm_logit": difference(warm, index),
                        "behavioral_logit": difference(behavioral, index),
                    }
                )
            )
    dump(out / "splits.json", partitions)
    return pd.concat(trial_rows, ignore_index=True), pd.concat(conditional_rows, ignore_index=True)


def summarize(trials, pairs, cfg, subjects, videos, out):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    n = cfg["bootstrap_draws"]
    s_draw = rng.multinomial(subjects, np.full(subjects, 1 / subjects), size=n)
    v_draw = rng.multinomial(videos, np.full(videos, 1 / videos), size=n)
    records = []
    for task in TASK_TO_INDEX:
        trial = trials[trials["task"] == task]
        quartet = pairs[pairs["task"] == task]
        y = trial["label"].to_numpy()
        q = quartet["main_diagonal"].to_numpy()
        null = loss(trial["global_logit"], y)
        cold_trial = loss(trial["cold_logit"], y)
        warm_trial = loss(trial["warm_logit"], y)
        trial_values = {
            "video_only_vs_train_prevalence": null - loss(trial["video_logit"], y),
            "cold_eeg_vs_train_prevalence": null - cold_trial,
            "warm_eeg_vs_train_prevalence": null - warm_trial,
            "warm_vs_cold_eeg": cold_trial - warm_trial,
        }
        cold_conditional = loss(quartet["cold_logit"], q)
        warm_conditional = loss(quartet["warm_logit"], q)
        quartet_values = {
            "cold_eeg_vs_uniform": np.log(2) - cold_conditional,
            "warm_eeg_vs_uniform": np.log(2) - warm_conditional,
            "warm_vs_cold_eeg": cold_conditional - warm_conditional,
            "behavioral_vs_uniform": np.log(2) - loss(quartet["behavioral_logit"], q),
        }
        trial_weights = s_draw[:, trial["s"]] * v_draw[:, trial["v"]]
        trial_n = trial_weights.sum(axis=1)
        if (trial_n == 0).any():
            raise ArithmeticError("Empty trial bootstrap draw")
        trial_samples = (
            np.einsum("bi,ij->bj", trial_weights, np.column_stack(list(trial_values.values())))
            / trial_n[:, None]
        )
        quartet_samples = two_way_draws(
            quartet, np.column_stack(list(quartet_values.values())), s_draw, v_draw
        )
        for unit, observed, samples in (
            ("trial", trial_values, trial_samples),
            ("quartet", quartet_values, quartet_samples),
        ):
            for (comparison, v), sample in zip(observed.items(), samples.T):
                lo, hi = np.quantile(sample, [0.025, 0.975])
                records.append(
                    {
                        "task": task,
                        "unit": unit,
                        "comparison": comparison,
                        "n": len(v),
                        "mean_log_gain": v.mean(),
                        "lo95": lo,
                        "hi95": hi,
                        "valid_draws": len(sample),
                    }
                )
    pd.DataFrame(records).to_csv(out / "summary.csv", index=False)


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "conditional-controls",
        {**cfg, "replacement_seed": REPLACEMENT_SEED, "config_sha256": sha256(CONFIG)},
        output_root=OUTPUT,
    ) as out:
        cache = load_deap_cache()
        subjects, videos = cache.y.shape[:2]
        features = extract_trial_views(cache, subjects, videos)[0]
        trials, pairs = evaluate(cache, features, cfg, out)
        trials.to_csv(out / "trial_predictions.csv.gz", index=False)
        pairs.to_csv(out / "quartet_predictions.csv.gz", index=False)
        summarize(trials, pairs, cfg, subjects, videos, out)
        print(f"Scored {len(trials)} trial and {len(pairs)} conditional comparisons.")


if __name__ == "__main__":
    main()
