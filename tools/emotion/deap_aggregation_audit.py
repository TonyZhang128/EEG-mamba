"""Rescore archived DEAP predictions across evaluation units and averaging rules."""

from collections import defaultdict
from itertools import combinations, product

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from tools.emotion.deap_diagnostic_run import load, recording, references

MODELS = (
    "acrnn",
    "cdcn",
    "dgcnn_de",
    "dgcnn_de_lds",
    "dgcnn_psd",
    "dgcnn_psd_lds",
    "eegnet",
    "lstm",
    "tsception",
)
PROTOCOLS = ("subject-dependent", "subject-independent")
TASKS = ("valence", "arousal")
SEEDS = (42, 43, 44, 45, 46)
SUBJECTS = [f"s{i:02d}" for i in range(1, 33)]
ENDPOINTS = ("trial_subject", "trial_pooled", "window_subject", "window_pooled")
BOOTSTRAP_SEED = 20261202
N_BOOT = 9999
TRIAL_KEY = ["subject", "trial_index"]


def subject_confusion(predictions):
    codes = 2 * predictions["label"].to_numpy() + predictions["prediction"].to_numpy()
    subjects = pd.Categorical(predictions["subject"], categories=SUBJECTS).codes
    if (subjects < 0).any() or not np.isin(predictions["label"], [0, 1]).all():
        raise ValueError("Invalid subject or label")
    if not np.isin(predictions["prediction"], [0, 1]).all():
        raise ValueError("Invalid prediction")
    return np.bincount(4 * subjects + codes, minlength=4 * len(SUBJECTS)).reshape(-1, 4)


def macro_f1(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    numerators = 2 * np.stack([tn, tp], axis=-1)
    denominators = numerators + (fp + fn)[..., None]
    class_f1 = np.divide(
        numerators,
        denominators,
        out=np.zeros_like(numerators, dtype=float),
        where=denominators > 0,
    )
    return class_f1.mean(axis=-1)


def read_predictions(run):
    partitions = load(run / "splits.json")
    expected = (
        pd.DataFrame(row for unit in partitions.values() for row in unit["test"])
        .set_index(TRIAL_KEY)["label"]
        .sort_index()
    )
    if expected.index.has_duplicates:
        raise ValueError(f"Duplicate test trials in {run.name}")
    trial = pd.read_csv(run / "trial_predictions.csv").set_index(TRIAL_KEY).sort_index()
    window = pd.read_csv(run / "window_predictions.csv")
    for frame in (trial, window):
        prob = frame["prob_high"]
        if not prob.between(0, 1).all() or not np.array_equal(frame["prediction"], prob >= 0.5):
            raise ValueError(f"Invalid archived probabilities in {run.name}")
    pd.testing.assert_series_equal(expected, trial["label"])
    by_trial = window.groupby(TRIAL_KEY)
    window_ids = by_trial["window_index"].agg(["size", "nunique", "min", "max"])
    if not (window_ids == [60, 60, 0, 59]).all().all():
        raise ValueError(f"Incomplete or duplicate windows in {run.name}")
    check = window.join(expected.rename("trial_label"), on=TRIAL_KEY)
    if not check["label"].eq(check["trial_label"]).all():
        raise ValueError(f"Window labels differ from the test split in {run.name}")
    means = by_trial["prob_high"].mean()
    pd.testing.assert_index_equal(means.index, expected.index)
    np.testing.assert_allclose(means, trial["prob_high"], atol=1e-7, rtol=0)
    return subject_confusion(trial.reset_index()), subject_confusion(window), expected


def endpoint_scores(counts, weights):
    """Counts are seed × model × subject × confusion cell. Weights are draw × subject."""
    present = counts[:, 0].sum(axis=-1) > 0
    np.testing.assert_array_equal(
        counts.sum(axis=-1) > 0, np.broadcast_to(present[:, None], counts.shape[:3])
    )
    denominators = np.einsum("bi,si->bs", weights, present)
    valid = (denominators > 0).all(axis=1)
    balanced = np.einsum("bi,smi->bsm", weights[valid], macro_f1(counts))
    balanced = balanced / denominators[valid, :, None]
    pooled = macro_f1(np.einsum("bi,smik->bsmk", weights[valid], counts))
    return balanced.mean(axis=1), pooled.mean(axis=1), valid


def analyze(archive, out):
    groups = defaultdict(dict)
    source_rows = []
    counts_rows = []
    for run, summary in archive:
        protocol, task, seed, model = (
            summary[k] for k in ("protocol", "task", "seed", "experiment")
        )
        key = (protocol, task, seed)
        if model in groups[key] or summary["protocol_version"] != "BP-001-v2.0":
            raise ValueError(f"Duplicate or non-v2.0 result in {run.name}")
        trial, window, labels = read_predictions(run)
        np.testing.assert_allclose(
            macro_f1(trial[trial.sum(axis=-1) > 0]).mean(),
            summary["subjects_macro"]["macro_f1"]["mean"],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            macro_f1(trial.sum(axis=0)),
            summary["pooled_trials"]["macro_f1"],
            atol=1e-12,
        )
        split_hash = summary["split_sha256"]
        file_hash = sha256(run / "splits.json")
        for previous in groups[key].values():
            if (split_hash, file_hash) != previous[:2]:
                raise ValueError(f"Unmatched splits in {run.name}")
            pd.testing.assert_series_equal(labels, previous[4])
        groups[key][model] = (split_hash, file_hash, trial, window, labels)
        source_rows.append(
            {
                "run_id": run.name,
                "protocol": protocol,
                "task": task,
                "seed": seed,
                "model": model,
                "split_id": split_hash,
                **{
                    f"{name}_sha256": sha256(run / f"{name}.csv")
                    for name in ("trial_predictions", "window_predictions")
                },
                "split_file_sha256": file_hash,
                "summary_sha256": sha256(run / "summary.json"),
            }
        )
        for unit, counts in (("trial", trial), ("window", window)):
            for subject, (tn, fp, fn, tp) in zip(SUBJECTS, counts):
                if tn + fp + fn + tp:
                    counts_rows.append((protocol, task, seed, model, unit, subject, tn, fp, fn, tp))

    if set(groups) != set(product(PROTOCOLS, TASKS, SEEDS)):
        raise ValueError("Unexpected protocol, task or seed coverage")
    if any(set(runs) != set(MODELS) for runs in groups.values()):
        raise ValueError("Unexpected model coverage")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = np.vstack(
        [
            np.ones(len(SUBJECTS), dtype=int),
            rng.multinomial(len(SUBJECTS), np.full(len(SUBJECTS), 1 / len(SUBJECTS)), size=N_BOOT),
        ]
    )
    score_rows, contrast_rows, rank_rows = [], [], []
    for protocol, task in product(PROTOCOLS, TASKS):
        trial, window = (
            np.stack(
                [[groups[protocol, task, seed][model][i] for model in MODELS] for seed in SEEDS]
            )
            for i in (2, 3)
        )
        ts, tp, trial_valid = endpoint_scores(trial, weights)
        ws, wp, window_valid = endpoint_scores(window, weights)
        np.testing.assert_array_equal(trial_valid, window_valid)
        scores = dict(zip(ENDPOINTS, (ts, tp, ws, wp)))
        prefix = {"protocol": protocol, "task": task}
        for endpoint, draws in scores.items():
            for model, point, samples in zip(MODELS, draws[0], draws[1:].T):
                lo, hi = np.quantile(samples, [0.025, 0.975])
                score_rows.append(
                    {
                        **prefix,
                        "model": model,
                        "endpoint": endpoint,
                        "macro_f1": point,
                        "lo": lo,
                        "hi": hi,
                        "bootstrap_valid": len(samples),
                    }
                )
        for first, second in combinations(ENDPOINTS, 2):
            a, b = scores[first], scores[second]
            differences = b - a
            for model, point, samples in zip(MODELS, differences[0], differences[1:].T):
                lo, hi = np.quantile(samples, [0.025, 0.975])
                contrast_rows.append(
                    {
                        **prefix,
                        "model": model,
                        "from": first,
                        "to": second,
                        "delta": point,
                        "lo": lo,
                        "hi": hi,
                    }
                )
            pair_signs = [
                np.sign([a[0, i] - a[0, j], b[0, i] - b[0, j]])
                for i, j in combinations(range(len(MODELS)), 2)
            ]
            reversed_count = sum(x * y < 0 for x, y in pair_signs)
            ties = sum(x * y == 0 for x, y in pair_signs)
            rank_rows.append(
                {
                    **prefix,
                    "from": first,
                    "to": second,
                    "reversed": reversed_count,
                    "ties": ties,
                    "pairs": len(pair_signs),
                    "winner_from": MODELS[np.argmax(a[0])],
                    "winner_to": MODELS[np.argmax(b[0])],
                }
            )
    for filename, rows in (
        ("inputs", source_rows),
        ("scores", score_rows),
        ("contrasts", contrast_rows),
        ("rank_reversals", rank_rows),
    ):
        pd.DataFrame(rows).to_csv(out / f"{filename}.csv", index=False)
    pd.DataFrame(
        counts_rows,
        columns=["protocol", "task", "seed", "model", "unit", "subject", "tn", "fp", "fn", "tp"],
    ).to_csv(out / "confusions.csv", index=False)
    print(f"Rescored {len(source_rows)} archived runs across four endpoints.")


def main():
    with recording(
        "aggregation-audit",
        {"bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": N_BOOT, "seed_values": SEEDS},
    ) as out:
        analyze(references(), out)


if __name__ == "__main__":
    main()
