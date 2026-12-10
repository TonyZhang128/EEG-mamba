"""Decompose diagonal and Fisher cross-fit scores by null covariance geometry."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fisher_crossfit import fisher_statistic, prepare_fisher, sample
from tools.emotion.deap_fixed_margin_global import (
    block_information,
    block_masks,
    block_statistics,
    features_for,
    local_scores,
)

OUTPUT = Path("runs/exp-023")
SEED = 20261224


def covariance(u):
    centered = u - u.mean(axis=0)
    return np.einsum("dbi,dbj->bij", centered, centered, optimize=True) / (len(u) - 1)


def edge_covariance(cov, weights, mask):
    edges = []
    for i, j in combinations(range(len(cov)), 2):
        if not (mask[i, j] or mask[j, i]):
            continue
        b = mask[i, j] * weights[i] + mask[j, i] * weights[j].T
        val = np.trace(b @ cov[j] @ b.T @ cov[i])
        edges.append((i, j, b, float(val)))
    return edges


def task_report(x, matrices, partitions, mask, task, rng, summary, power):
    pieces = [block_information(y, b) for y, b in zip(matrices, partitions, strict=True)]
    fit = sample(matrices, pieces, rng, 2048)
    confirm = sample(matrices, pieces, rng, 3999)
    u, scale = local_scores(x, fit, partitions)
    q, _ = local_scores(x, confirm, partitions)
    c = covariance(u)
    fisher = prepare_fisher(u, mask, scale)
    diagonal = np.array([np.diag(w) for w in scale])
    operators = {"diagonal": diagonal, "fisher": fisher}
    samples = {
        "diagonal": block_statistics(q, scale, mask),
        "fisher": fisher_statistic(q, fisher, mask),
    }
    standard = np.maximum(x.std(axis=(0, 1)), 1e-12)
    normalized_cov = c.sum(axis=0) / (standard[:, None] * standard[None])
    eigen, eigenvec = np.linalg.eigh(normalized_cov)
    use_indices = (("top", len(eigen) - 1), ("middle", len(eigen) // 2), ("lower", len(eigen) // 4))
    directions = {name: eigenvec[:, i] / standard for name, i in use_indices}
    directions.update(
        {f"random_{i:02d}": rng.normal(size=len(standard)) / standard for i in range(12)}
    )
    all_scores = {}
    heights = {}
    for name, w in directions.items():
        field = []
        for block, strata in zip(partitions, pieces, strict=True):
            hh = np.einsum(
                "ijd,d->ij",
                x[np.asarray(block["test_subject"])[:, None], np.asarray(block["test_video"])],
                w,
            )
            for g, _ in strata:
                hh[g] = interaction(hh[g])
            field.append(hh)
        raw = np.sqrt(np.mean(np.stack(field) ** 2))
        all_scores[name] = [a / max(raw, 1e-12) for a in field]
        heights[name] = w / max(raw, 1e-12)

    for method, weights in operators.items():
        edges = edge_covariance(c, weights, mask)
        v = sum(e[-1] for e in edges)
        for label, w in heights.items():
            a = np.einsum("bij,j->bi", c, w)
            drift = sum(a[i] @ b @ a[j] for i, j, b, _ in edges)
            summary.append(
                {
                    "task": task,
                    "method": method,
                    "direction": label,
                    "var_formula": v,
                    "var_independent_mc": samples[method].var(ddof=1),
                    "local_drift": drift,
                    "drift_over_sdev": drift / np.sqrt(v),
                }
            )
        for name in ("top", "lower"):
            for strength in (0.25, 0.5):
                if method == "diagonal":
                    # Common alternative draws for the named direction in both methods.
                    baseline = np.random.default_rng(SEED + len(summary) + int(strength * 100))
                    sims = sample(
                        matrices,
                        pieces,
                        baseline,
                        300,
                        score=[strength * t for t in all_scores[name]],
                    )
                    if name == "top" and strength == 0.25:
                        drawn = {}
                    drawn[name, strength] = local_scores(x, sims, partitions)[0]
                u_sim = drawn[name, strength]
                stat = (
                    block_statistics(u_sim, scale, mask)
                    if method == "diagonal"
                    else fisher_statistic(u_sim, fisher, mask)
                )
                p = (1 + (samples[method][:, None] >= stat).sum(axis=0)) / (
                    len(samples[method]) + 1
                )
                power.append(
                    {
                        "task": task,
                        "method": method,
                        "direction": name,
                        "strength": strength,
                        "draws": len(p),
                        "reject": (p <= 0.025).mean(),
                    }
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    sources = (args.whole_tables, args.frozen)
    with recording(
        "conditional-score-geometry",
        {"seed": SEED, "covariance": 2048, "audit": 3999},
        output_root=OUTPUT,
    ) as out:
        for source in sources:
            verify(source)
        if load(sources[0] / "data.json") != load(sources[1] / "data.json"):
            raise ValueError("Source datasets differ")
        dump(out / "inputs.json", {p.name: sha256(p / "sha256.json") for p in sources})
        features, labels, partitions = features_for(*sources)
        x = features[0]
        mask = block_masks(partitions)
        rng = np.random.default_rng(SEED)
        reports, powers = [], []
        for d, task in enumerate(("valence", "arousal")):
            y = [
                labels[np.asarray(b["test_subject"])[:, None], np.asarray(b["test_video"]), d]
                for b in partitions
            ]
            task_report(x, y, partitions, mask, task, rng, reports, powers)
        pd.DataFrame(reports).to_csv(out / "summary.csv", index=False)
        pd.DataFrame(powers).to_csv(out / "finite_power.csv", index=False)
