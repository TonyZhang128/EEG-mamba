"""Pair the synchronized EEGMamba runs with the previously declared DEAP references."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from tools.emotion.deap_aggregation_audit import SUBJECTS, macro_f1, subject_confusion
from tools.emotion.deap_diagnostic_run import dump, load, recording, references

ROOT = Path("runs/exp-004")
OUTPUT = Path("runs/exp-014")
SEED = 20261216
N_DRAWS = 9999
SEEDS = list(range(42, 47))
REF = {
    ("subject-dependent", "valence"): "dgcnn_de_lds",
    ("subject-dependent", "arousal"): "dgcnn_de_lds",
    ("subject-independent", "valence"): "cdcn",
    ("subject-independent", "arousal"): "dgcnn_psd_lds",
}


def index(runs, predicate):
    by_key = {}
    for path, meta in runs:
        key = (meta["protocol"], meta["task"], meta["seed"])
        if predicate(meta):
            if key in by_key:
                raise ValueError(f"Duplicate formal result: {key}")
            by_key[key] = path, meta
    return by_key


def trial_frames(paths, metas):
    a, b = metas
    if a["split_sha256"] != b["split_sha256"] or a["data_sha256"] != b["data_sha256"]:
        raise ValueError("Data and split fingerprints must match")
    key = ["subject", "trial_index"]
    left, right = [
        pd.read_csv(d / "trial_predictions.csv").sort_values(key).reset_index(drop=True)
        for d in paths
    ]
    for d, df in zip(paths, (left, right), strict=True):
        if sha256(d / "splits.json") != a["split_sha256"]:
            raise ValueError(f"Mismatched split bytes in {d.name}")
        if df.duplicated(key).any() or not df["prob_high"].between(0, 1).all():
            raise ValueError(f"Invalid prediction rows in {d.name}")
        np.testing.assert_array_equal(df["prediction"].values, df["prob_high"].values >= 0.5)
    pd.testing.assert_frame_equal(left[key + ["label"]], right[key + ["label"]])
    return left, right


def stat(frame):
    indexed_metrics = (
        frame.assign(loss=(frame["prob_high"] - frame["label"]) ** 2)
        .groupby("subject")["loss"]
        .mean()
        .reindex(SUBJECTS)
        .fillna(0)
        .to_numpy()
    )
    cm = subject_confusion(frame)
    return cm, indexed_metrics


def bootstrap(estimates, active, rng):
    test_subjects = active.any(axis=0)
    n = test_subjects.sum()
    weights = rng.multinomial(n, np.full(n, 1 / n), size=N_DRAWS)
    counts = weights @ active[:, test_subjects].T
    valid = (counts > 0).all(axis=1)
    resampled = np.einsum("bs,ks->bk", weights[valid], estimates[:, test_subjects])
    return (resampled / counts[valid]).mean(axis=1)


def formal_runs():
    available = []
    for p in sorted(ROOT.glob("*/summary.json")):
        meta = load(p)
        if meta["experiment"] == "eegmamba" and meta["status"] == "completed" and not meta["smoke"]:
            available.append((p.parent, meta))
    return available


def run(out):
    eeg = index(formal_runs(), lambda s: s["variant"] == "baseline")
    reference = index(references(), lambda s: s["experiment"] == REF[s["protocol"], s["task"]])
    expected = {(*key, seed) for key, seed in product(REF, SEEDS)}
    if set(eeg) != expected or set(reference) != expected:
        raise ValueError("The 20 common protocol/task/seed cells must be complete")
    rng = np.random.default_rng(SEED)
    inputs = {}
    summaries, seed_values = [], []
    for (protocol, task), comparator in REF.items():
        all_confusions, all_briers = [], []
        for seed in SEEDS:
            key = (protocol, task, seed)
            (d1, m1), (d2, m2) = eeg[key], reference[key]
            frames = trial_frames((d1, d2), (m1, m2))
            metrics = [stat(df) for df in frames]
            all_confusions.append([item[0] for item in metrics])
            all_briers.append([item[1] for item in metrics])
            for d in (d1, d2):
                inputs[d.name] = {
                    f: sha256(d / f)
                    for f in ("summary.json", "splits.json", "trial_predictions.csv")
                }
        cms = np.asarray(all_confusions)
        briers = np.asarray(all_briers)
        active = cms[:, 0].sum(axis=-1) > 0
        np.testing.assert_array_equal(active, cms[:, 1].sum(axis=-1) > 0)
        n = active.sum(axis=1)
        within = macro_f1(cms)
        pooled = macro_f1(cms.sum(axis=2))
        deltas = within[:, 0] - within[:, 1]
        boot = bootstrap(deltas, active, rng)
        delta_seed = deltas.sum(axis=1) / n
        lo, hi = np.quantile(boot, [0.025, 0.975])
        simultaneous_lo, simultaneous_hi = np.quantile(boot, [0.00625, 0.99375])
        present = active.any(axis=0)
        compare_subject = (deltas.sum(axis=0)[present] / active[:, present].sum(axis=0)).mean()
        run_means = within.sum(axis=2) / n[:, None]
        for seed, means, pools, diff, count in zip(SEEDS, run_means, pooled, delta_seed, n):
            seed_values.append(
                {
                    "protocol": protocol,
                    "task": task,
                    "seed": seed,
                    "eegmamba": means[0],
                    "reference": means[1],
                    "delta": diff,
                    "pooled_delta": pools[0] - pools[1],
                    "subjects": count,
                }
            )
        summaries.append(
            {
                "protocol": protocol,
                "task": task,
                "comparator": comparator,
                "eegmamba": run_means[:, 0].mean(),
                "reference": run_means[:, 1].mean(),
                "delta": delta_seed.mean(),
                "lo95": lo,
                "hi95": hi,
                "lo9875": simultaneous_lo,
                "hi9875": simultaneous_hi,
                "pooled_delta": (pooled[:, 0] - pooled[:, 1]).mean(),
                "subject_first_delta": compare_subject,
                "distinct_subjects": int(present.sum()),
                "brier_increase": ((briers[:, 0] - briers[:, 1]).sum(axis=1) / n).mean(),
                "valid_bootstrap_draws": len(boot),
            }
        )
    dump(out / "inputs.json", inputs)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(seed_values).to_csv(out / "per_seed.csv", index=False)


if __name__ == "__main__":
    with recording("eegmamba-paired", {"seed": SEED, "draws": N_DRAWS}, output_root=OUTPUT) as dest:
        run(dest)
