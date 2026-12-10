"""Subject-cluster inference on fixed test predictions, retaining the five original splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from tools.emotion.deap_diagnostic_run import dump, load, recording, references

N = 9999
SEED = 1701
REF = {
    ("subject-dependent", "valence"): "dgcnn_de_lds",
    ("subject-dependent", "arousal"): "dgcnn_de_lds",
    ("subject-independent", "valence"): "cdcn",
    ("subject-independent", "arousal"): "dgcnn_psd_lds",
}


def macro(cm):
    tn, fp, fn, tp = np.moveaxis(cm, -1, 0)
    return tn / np.maximum(2 * tn + fp + fn, 1) + tp / np.maximum(2 * tp + fp + fn, 1)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def collect(classic, out, svm_runs=()):
    records, inputs, predictions = [], {}, []
    for d, s in references():
        proto, task, seed = (s[k] for k in ("protocol", "task", "seed"))
        df = pd.read_csv(d / "trial_predictions.csv")
        df["model"] = s["experiment"]
        inputs[d.name] = sha256(d / "trial_predictions.csv")
        if s["experiment"] == "eegnet":
            partition = f"{proto}_{task}_{seed}"
            partitions = [classic / partition]
            if svm_runs:
                found = [
                    path / partition
                    for path in svm_runs
                    if (path / partition / "trial_predictions.csv").is_file()
                ]
                if len(found) != 1:
                    raise ValueError(f"Expected one matched SVM for {partition}, found {found}")
                partitions.extend(found)
            key = ["subject", "trial_index", "label"]
            expected = df[key].values
            components = [df]
            for other in partitions:
                assert sha256(other / "splits.json") == s["split_sha256"]
                inputs[str(other)] = sha256(other / "trial_predictions.csv")
                add = pd.read_csv(other / "trial_predictions.csv")
                for _, g in add.groupby("model"):
                    np.testing.assert_array_equal(g[key].values, expected)
                components.append(add)
            df = pd.concat(components)
        df = df.assign(protocol=proto, task=task, seed=seed)
        predictions.append(df)
        for (name, subject), g in df.groupby(["model", "subject"]):
            tn, fp, fn, tp = np.bincount(2 * g.label + g.prediction, minlength=4)
            records.append(
                {
                    "protocol": proto,
                    "task": task,
                    "seed": seed,
                    "model": name,
                    "subject": subject,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "macro_f1": macro([tn, fp, fn, tp]),
                    "brier": np.mean((g.label - g.prob_high) ** 2),
                }
            )
    pd.concat(predictions).to_csv(out / "trial_predictions.csv.gz", index=False)
    dump(out / "input_hashes.json", inputs)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "per_subject_seed.csv", index=False)
    return frame


def confusion_by_seed(g, name, ix, seeds):
    rows = g[g.model == name].set_index(["seed", "subject"]).reindex(ix)
    return rows[["tn", "fp", "fn", "tp"]].fillna(0).to_numpy(dtype=int).reshape(len(seeds), -1, 4)


def centered_test(d, active, signs):
    contributions = (d * active / active.sum(1)[:, None]).mean(0)
    null = np.einsum("ij,j->i", signs, contributions)
    return (1 + np.count_nonzero(null >= contributions.sum() - 1e-14)) / (1 + N)


def analyze(frame, out):
    summary, per_seed, nulls, comparisons = [], [], {}, []
    for (protocol, task), g in frame.groupby(["protocol", "task"]):
        seeds = sorted(g.seed.unique())
        ix = pd.MultiIndex.from_product(
            [seeds, sorted(g.subject.unique())], names=["seed", "subject"]
        )

        ref = confusion_by_seed(g, REF[protocol, task], ix, seeds)
        rng = np.random.default_rng(SEED)
        subjects = ref.shape[1]
        active = ref.sum(-1) > 0
        # Resample subjects once per draw across all split seeds and models.
        weights = rng.multinomial(subjects, np.full(subjects, 1 / subjects), size=N)
        counts = weights @ active.T
        keep = (counts > 0).all(1)
        weights, counts = weights[keep], counts[keep]
        signs = rng.choice([-1.0, 1.0], size=(N, subjects))
        for name in sorted(g.model.unique()):
            cm = confusion_by_seed(g, name, ix, seeds)
            score = macro(cm)
            means = score.sum(1) / active.sum(1)
            pooled = macro(cm.sum(1))
            boots = (np.einsum("bs,ks->bk", weights, score) / counts).mean(1)
            pooled_ci = macro(np.einsum("bs,kst->bkt", weights, cm)).mean(1)

            diff = score - macro(ref)
            paired_ci = (np.einsum("bs,ks->bk", weights, diff) / counts).mean(1)
            if name == "de_lr":
                for comparator in ("lstm", "eegnet", "tsception", REF[protocol, task]):
                    delta = score - macro(confusion_by_seed(g, comparator, ix, seeds))
                    boots_delta = (np.einsum("bs,ks->bk", weights, delta) / counts).mean(1)
                    comparisons.append(
                        {
                            "protocol": protocol,
                            "task": task,
                            "reference": comparator,
                            "delta": (delta.sum(1) / active.sum(1)).mean(),
                            "lo": np.quantile(boots_delta, 0.025),
                            "hi": np.quantile(boots_delta, 0.975),
                            "p": centered_test(delta, active, signs),
                        }
                    )
            permutation_p = []
            for i, m in enumerate(cm):
                a = m[active[i]]
                n0, n1 = a[:, 0] + a[:, 1], a[:, 2] + a[:, 3]
                k = a[:, 1] + a[:, 3]
                # Exact conditional distribution of TP under within-subject trial label exchangeability.
                tp = rng.hypergeometric(n1, n0, k, size=(N, len(a)))
                fp, fn = k - tp, n1 - tp
                null = macro(np.stack([n0 - fp, fp, fn, tp], axis=-1)).mean(1)
                key = f"{protocol}_{task}_{name}_{seeds[i]}"
                nulls[key] = null.astype("f4")
                p = (1 + (null >= means[i] - 1e-14).sum()) / (1 + N)
                permutation_p.append(p)
                per_seed.append(
                    {
                        "protocol": protocol,
                        "task": task,
                        "model": name,
                        "seed": seeds[i],
                        "subject_f1": means[i],
                        "pooled_f1": pooled[i],
                        "p_label": p,
                        "null_mean": null.mean(),
                        "null025": np.quantile(null, 0.025),
                        "null975": np.quantile(null, 0.975),
                    }
                )
            summary.append(
                {
                    "protocol": protocol,
                    "task": task,
                    "model": name,
                    "subject_f1": means.mean(),
                    "seed_sd": means.std(ddof=1),
                    "pooled_f1": pooled.mean(),
                    "lo": np.quantile(boots, 0.025),
                    "hi": np.quantile(boots, 0.975),
                    "pooled_lo": np.quantile(pooled_ci, 0.025),
                    "pooled_hi": np.quantile(pooled_ci, 0.975),
                    "p_above_half": centered_test(score - 0.5, active, signs),
                    "p_label_all_seeds": max(permutation_p),
                    "reference": REF[protocol, task],
                    "delta": ((diff.sum(1) / active.sum(1)).mean()),
                    "delta_lo": np.quantile(paired_ci, 0.025),
                    "delta_hi": np.quantile(paired_ci, 0.975),
                    "p_vs_reference": centered_test(diff, active, signs),
                    "bootstrap_valid": len(boots),
                }
            )
    paired = pd.DataFrame(comparisons)
    paired["p_holm_16"] = holm(paired.p)
    paired.to_csv(out / "de_lr_paired.csv", index=False)
    result = pd.DataFrame(summary)
    for field in ["p_above_half", "p_vs_reference", "p_label_all_seeds"]:
        result[field + "_holm"] = result.groupby(["protocol", "task"])[field].transform(holm)
    result.to_csv(out / "baseline.csv", index=False)
    pd.DataFrame(per_seed).to_csv(out / "per_seed.csv", index=False)
    np.savez_compressed(out / "permutation_nulls.npz", **nulls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("classic", type=Path)
    parser.add_argument("--svm-runs", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    for run in [args.classic, *args.svm_runs]:
        assert load(run / "status.json")["status"] == "completed"
    with recording(
        "statistics",
        {
            "classic": str(args.classic),
            "svm_runs": list(map(str, args.svm_runs)),
            "replicates": N,
            "rng_seed": SEED,
        },
    ) as out:
        analyze(collect(args.classic, out, args.svm_runs), out)
