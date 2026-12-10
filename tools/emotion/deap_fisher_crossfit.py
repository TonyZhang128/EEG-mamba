"""Refit the global conditional score statistic using training-only Fisher covariance."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin_global import (
    MODELS,
    block_information,
    block_masks,
    block_statistics,
    draw_labels,
    features_for,
    holm,
    local_scores,
)

OUTPUT = Path("runs/exp-022")
SEED = 20261223
COVARIANCE_DRAWS = 1024
TEST_DRAWS = 2999
ALT_DRAWS = 400
RIDGE = 0.2


def prepare_fisher(u, mask, precision):
    centered = u - u.mean(axis=0)
    covariances = np.einsum("dbi,dbj->bij", centered, centered, optimize=True) / (len(u) - 1)
    training = np.einsum("bk,kij->bij", mask, covariances, optimize=True)
    scale = np.sqrt(precision)
    transformed = training * scale[:, :, None] * scale[:, None, :]
    dimension = transformed.shape[-1]
    inverse = []
    for m in transformed:
        prior = max(1e-10, RIDGE * float(np.trace(m)) / dimension)
        inverse.append(solve(m + prior * np.eye(dimension), np.eye(dimension), assume_a="pos"))
    return np.stack(inverse) * scale[:, :, None] * scale[:, None, :]


def fisher_statistic(u, inverse, mask):
    train = np.einsum("bk,dkf->dbf", mask, u, optimize=True)
    out = np.zeros(len(u))
    for b in range(u.shape[1]):
        out += np.einsum("di,di->d", train[:, b] @ inverse[b], u[:, b])
    return out


def rank(stat):
    return float((1 + (stat[1:] >= stat[0]).sum()) / len(stat))


def sample(matrices, panes, rng, count, *, observed=False, score=None):
    if score is None:
        score = [None] * len(matrices)
    return [
        draw_labels(y, p, count, rng, include_observed=observed, h=h)
        for y, p, h in zip(matrices, panes, score, strict=True)
    ]


def one_task(features, labels, partitions, mask, rng, task, reports, sims):
    panes = [block_information(y, b) for y, b in zip(labels, partitions, strict=True)]
    cov = sample(labels, panes, rng, COVARIANCE_DRAWS)
    permuted = sample(labels, panes, rng, TEST_DRAWS, observed=True)
    stored = {}
    for name, x in zip(MODELS, features, strict=True):
        u_cov, norm = local_scores(x, cov, partitions)
        inv = prepare_fisher(u_cov, mask, norm)
        u_test, _ = local_scores(x, permuted, partitions)
        reference = block_statistics(u_test, norm, mask)
        fisher = fisher_statistic(u_test, inv, mask)
        for method, value in (("diagonal", reference), ("fisher", fisher)):
            reports.append(
                {
                    "task": task,
                    "model": name,
                    "method": method,
                    "statistic": value[0],
                    "null_sdev": value[1:].std(),
                    "p": rank(value),
                }
            )
        if name == "de":
            stored[name] = (norm, inv, reference[1:], fisher[1:])
    norm, inv, ref, fish = stored["de"]
    x = features[0]
    w = rng.standard_normal(x.shape[-1]) / np.maximum(x.std(axis=(0, 1)), 1e-12)
    dirs = []
    for block, pieces in zip(partitions, panes, strict=True):
        ii, jj = np.asarray(block["test_subject"]), np.asarray(block["test_video"])
        h = np.einsum("ijd,d->ij", x[ii[:, None], jj], w)
        for g, _ in pieces:
            h[g] = interaction(h[g])
        dirs.append(h / max(1e-12, h.std()))
    for strength in (0, 0.25, 0.5):
        y = sample(labels, panes, rng, ALT_DRAWS, score=[strength * q for q in dirs])
        u, _ = local_scores(x, y, partitions)
        for name, stats, nul in (
            ("diagonal", block_statistics(u, norm, mask), ref),
            ("fisher", fisher_statistic(u, inv, mask), fish),
        ):
            p = (1 + (nul[:, None] >= stats).sum(axis=0)) / (1 + len(nul))
            sims.append(
                {
                    "task": task,
                    "method": name,
                    "strength": strength,
                    "draws": len(p),
                    "rejection_rate": (p <= 0.025).mean(),
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    inputs = (args.whole_tables, args.frozen)
    with recording(
        "fisher-crossfit",
        {
            "seed": SEED,
            "reference_draws": TEST_DRAWS,
            "covariance_draws": COVARIANCE_DRAWS,
            "ridge": RIDGE,
        },
        output_root=OUTPUT,
    ) as out:
        for source in inputs:
            verify(source)
        if load(inputs[0] / "data.json") != load(inputs[1] / "data.json"):
            raise ValueError("Input runs used different data")
        dump(out / "inputs.json", {p.name: sha256(p / "sha256.json") for p in inputs})
        features, rating, partitions = features_for(*inputs)
        mask = block_masks(partitions)
        if not np.all(mask.sum(axis=1) == 12) or np.trace(mask) != 0:
            raise ValueError("Incorrect training block edges")
        rng = np.random.default_rng(SEED)
        scores, power = [], []
        for dim, task in enumerate(("valence", "arousal")):
            matrices = [
                rating[np.asarray(a["test_subject"])[:, None], np.asarray(a["test_video"]), dim]
                for a in partitions
            ]
            one_task(features, matrices, partitions, mask, rng, task, scores, power)
        frame = pd.DataFrame(scores)
        frame["p_holm"] = holm(frame.p)
        frame.to_csv(out / "summary.csv", index=False)
        pd.DataFrame(power).to_csv(out / "power.csv", index=False)
