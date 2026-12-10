"""Check the portable common-montage frontend with both DEAP axes truly withheld."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.evaluation.margin_sensitivity import observed_interaction
from src.tasks.emotion.models.deap_conditional import fit_trial_logit
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp, table_statistics
from tools.emotion.deap_fixed_margin_sites import subgroup_indices
from tools.emotion.freeze_deap_transfer_probe import trial_features

OUTPUT = Path("runs/exp-029")
SEED = 20261229


def scale_within_sites(h, groups):
    residual = np.zeros(h.shape)
    for g in groups:
        mask = np.ones(h[g].shape, dtype=bool)
        residual[g] = observed_interaction(h[g], mask)
    return residual / max(1e-12, np.sqrt(np.mean(residual**2)))


def evaluate(whole, x, ratings, config, out):
    scopes = load(whole / "splits.json")
    old_names = load(whole / "models.json")
    scales = np.asarray(config["scales"])
    rng = np.random.default_rng(SEED)
    rows = []
    with np.load(whole / "tables.npz") as original:
        for block in scopes:
            cell = block["cell"]
            ts, tv, ss, sv = (
                np.asarray(block[name])
                for name in ("train_subject", "train_video", "test_subject", "test_video")
            )
            if np.intersect1d(ts, ss).size or np.intersect1d(tv, sv).size:
                raise ValueError("A held-out axis appears in training")
            train = x[ts[:, None], tv].reshape(-1, x.shape[-1])
            test = x[ss[:, None], sv]
            center = train.mean(axis=0)
            std = np.maximum(train.std(axis=0), 1e-12)
            sites = subgroup_indices(ss)
            for index, task in enumerate(("valence", "arousal")):
                y = (ratings[ts[:, None], tv, index] > config["deap_threshold"]).ravel().astype(int)
                w, b = fit_trial_logit((train - center) / std, y, config["ridge"], intercept=True)
                common = np.einsum("ijd,d->ij", (test - center) / std, w) + b
                old = original[f"{task}_{cell}_scores"][old_names.index("de_full_pointwise")]
                target = original[f"{task}_{cell}_labels"]
                np.testing.assert_array_equal(
                    target, ratings[ss[:, None], sv, index] > config["deap_threshold"]
                )
                directions = np.stack(
                    [common, old, scale_within_sites(common, sites), scale_within_sites(old, sites)]
                )
                entropy, e, p, _, _ = table_statistics(
                    target, directions, scales, 3999, rng, strata=sites
                )
                for name, ll, q in zip(
                    ("common_raw", "full_raw", "common_rms", "full_rms"), e, p, strict=True
                ):
                    rows.append(
                        {
                            "task": task,
                            "model": name,
                            "cell": cell,
                            "log_e": mean_exp(ll),
                            "p_direction": q,
                            "log_support": entropy,
                        }
                    )
    f = pd.DataFrame(rows)
    f.to_csv(out / "rectangles.csv", index=False)
    summary = []
    for (task, name), g in f.groupby(["task", "model"]):
        summary.append(
            {
                "task": task,
                "model": name,
                "e_mean": np.exp(mean_exp(g.log_e)),
                "bonferroni_p": min(1, len(g) * g.p_direction.min()),
            }
        )
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    with recording("common-montage-cv", {"seed": SEED, "draws": 3999}, output_root=OUTPUT) as out:
        for path in (args.whole, args.probe):
            verify(path)
        dump(
            out / "inputs.json",
            {p.name: sha256(p / "sha256.json") for p in (args.whole, args.probe)},
        )
        config = load(args.probe / "config.json")
        cache = load_deap_cache()
        n, m = cache.y.shape[:2]
        channels = [cache.meta["channels"].index(ch) for ch in config["channels"]]
        features = np.stack(
            [trial_features(cache.x[s, v, channels], config) for s, v in np.ndindex((n, m))]
        ).reshape(n, m, -1)
        evaluate(args.whole, features, cache.y, config, out)
