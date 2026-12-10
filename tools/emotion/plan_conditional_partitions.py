"""Study label-blind partition design and its exact conditional information."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from src.tasks.emotion.evaluation.margin_sensitivity import observed_interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp
from tools.emotion.evaluate_dreamer_locked import run_scores
from tools.emotion.freeze_deap_transfer_probe import trial_features

OUTPUT = Path("runs/exp-021")
SEED = 20261222
TEMPLATES = 5
REPLICATES = 48
CANDIDATES = 32
STRENGTH = (0, 0.25, 0.5)


def split_candidates(h, mask, rng):
    def candidate():
        n, m = h.shape
        return list(
            product(np.array_split(rng.permutation(n), 3), np.array_split(rng.permutation(m), 3))
        )

    def proxy(blocks):
        total = 0.0
        for s, v in blocks:
            indices = np.ix_(s, v)
            residual = observed_interaction(h[indices], mask[indices])
            total += np.sum(residual**2)
        return total

    proposals = [candidate() for _ in range(CANDIDATES)]
    values = [proxy(blocks) for blocks in proposals]
    best = int(np.argmax(values))
    return {"random": (proposals[0], values[0]), "blind": (proposals[best], values[best])}


def evaluate(y, h, mask, blocks, scales):
    ratios = np.zeros_like(scales)
    information = entropy = 0.0
    for ss, vv in blocks:
        key = np.ix_(ss, vv)
        fiber = MarginFiber(y[key], mask[key])
        score = h[key]
        ratios += log_e(fiber, y[key], scales[:, None, None] * score)
        _, variance = fiber.score_moments(score)
        information += variance
        entropy += fiber.log_size
    return float(mean_exp(ratios)), information, entropy


def prepare_scores(cfg, model):
    cache = load_deap_cache()
    n, s = cache.y.shape[:2]
    matching = [cache.meta["channels"].index(ch) for ch in cfg["channels"]]
    feats = np.stack(
        [trial_features(cache.x[i, j, matching], cfg) for i, j in np.ndindex((n, s))]
    ).reshape(n, s, -1)
    with np.load(model) as p:
        return run_scores(feats, p)


def run(scores, cfg, out):
    rng = np.random.default_rng(SEED)
    n, m = scores.shape[:2]
    scales = np.asarray(cfg["scales"])
    rows, plans = [], []
    for k in range(TEMPLATES):
        ids = rng.choice(n, 23, replace=False)
        clips = rng.choice(m, 18, replace=False)
        nuisance = 1.6 * rng.normal(size=(23, 1)) + 1.6 * rng.normal(size=(1, 18))
        unif = rng.random((REPLICATES, 23, 18))
        for task, ai in (("valence", 0), ("arousal", 1)):
            x = scores[ids[:, None], clips, ai]
            for layout in ("complete", "random_75"):
                mask = np.ones(x.shape, dtype=bool)
                if layout == "random_75":
                    mask.flat[rng.choice(mask.size, round(mask.size / 4), replace=False)] = False
                h = observed_interaction(x, mask)
                h /= max(1e-12, np.sqrt((h * h).sum() / mask.sum()))
                candidates = split_candidates(h, mask, rng)
                for plan, (blocks, proxy) in candidates.items():
                    plans.append(
                        {
                            "template": k,
                            "task": task,
                            "mask": layout,
                            "plan": plan,
                            "proxy": proxy,
                            "blocks": [[s.tolist(), v.tolist()] for s, v in blocks],
                        }
                    )
                for strength in STRENGTH:
                    y = (unif < expit(nuisance + strength * h)).astype(int)
                    for rep, labels in enumerate(y):
                        for plan, (blocks, proxy) in candidates.items():
                            log_e_mean, information, entropy = evaluate(
                                labels, h, mask, blocks, scales
                            )
                            rows.append(
                                {
                                    "template": k,
                                    "task": task,
                                    "mask": layout,
                                    "plan": plan,
                                    "replicate": rep,
                                    "strength": strength,
                                    "proxy": proxy,
                                    "log_e": log_e_mean,
                                    "information": information,
                                    "log_support": entropy,
                                    "reject": log_e_mean >= np.log(1 / cfg["alpha_per_task"]),
                                }
                            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "studies.csv", index=False)
    dump(out / "plans.json", plans)
    (
        frame.groupby(["task", "mask", "plan", "strength"])[
            ["proxy", "information", "log_support", "reject"]
        ]
        .mean()
        .reset_index()
        .to_csv(out / "summary.csv", index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe_run", type=Path)
    args = parser.parse_args()
    with recording(
        "conditional-partitions",
        {"seed": SEED, "templates": TEMPLATES, "replicates": REPLICATES, "candidates": CANDIDATES},
        output_root=OUTPUT,
    ) as out:
        verify(args.probe_run)
        dump(out / "inputs.json", {args.probe_run.name: sha256(args.probe_run / "sha256.json")})
        config = load(args.probe_run / "config.json")
        run(prepare_scores(config, args.probe_run / "frozen_probe.npz"), config, out)
