"""Stress-test whole-table and overlapping-quartet tests under exact generators."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from scipy.special import log_expit

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.models.deap_conditional import difference
from tools.emotion.deap_diagnostic_run import recording
from tools.emotion.deap_fixed_margin import CONFIG, OUTPUT, mean_exp


def quartet_product(labels, h):
    pairs = np.array(list(combinations(range(h.shape[0]), 2)))
    idx = np.column_stack([np.repeat(pairs, len(pairs), axis=0), np.tile(pairs, (len(pairs), 1))])
    s, t, v, w = idx.T
    a, b, c, d = labels[:, s, v], labels[:, s, w], labels[:, t, v], labels[:, t, w]
    eligible = (a == d) & (b == c) & (a != b)
    directed = (2 * a - 1) * difference(h, idx)
    return np.where(eligible, np.log(2) + log_expit(directed), 0).sum(axis=1)


def simulate(cfg, out):
    rng = np.random.default_rng(cfg["simulation_seed"])
    size = cfg["simulation_draws"]
    scales = np.array(cfg["scales"])
    rows = []
    for n in (4, 8):
        start = perf_counter()
        balanced = np.indices((n, n)).sum(axis=0) % 2
        fiber = MarginFiber(balanced)
        h = interaction(rng.standard_normal((n, n)))
        h /= h.std()
        orthogonal = interaction(rng.standard_normal((n, n)))
        orthogonal -= h * (orthogonal * h).sum() / (h * h).sum()
        orthogonal /= orthogonal.std()
        partition = fiber.log_partition(scales[:, None, None] * h)
        uniform = fiber.sample(size, rng)
        cases = {
            "additive_null": uniform,
            "weak_alternative": fiber.sample(size, rng, scores=0.25 * h),
            "strong_alternative": fiber.sample(size, rng, scores=0.75 * h),
            "orthogonal_interaction": fiber.sample(size, rng, scores=1.5 * orthogonal),
            "latent_direction_mixture": np.concatenate(
                [
                    fiber.sample(size // 2, rng, scores=h),
                    fiber.sample(size - size // 2, rng, scores=-h),
                ]
            ),
        }
        for scenario, tables in cases.items():
            stat = np.einsum("dij,ij->d", tables, h)
            mixed = mean_exp(stat[:, None] * scales - partition + fiber.log_size, axis=1)
            unscaled = stat - partition[-1] + fiber.log_size
            pseudo = quartet_product(tables, h)
            for test, log_ratio in [
                ("whole_table_scaled_mixture", mixed),
                ("whole_table_unscaled", unscaled),
                ("overlap_product", pseudo),
            ]:
                rows.append(
                    {
                        "side": n,
                        "scenario": scenario,
                        "test": test,
                        "draws": size,
                        "log_fiber_size": fiber.log_size,
                        "rejection_rate_e20": (log_ratio >= np.log(20)).mean(),
                        "mean_log_ratio": log_ratio.mean(),
                        "log_mean_ratio": mean_exp(log_ratio),
                        "seconds_since_start": perf_counter() - start,
                    }
                )
    pd.DataFrame(rows).to_csv(out / "simulation.csv", index=False)


if __name__ == "__main__":
    config = yaml.safe_load(CONFIG.read_text())
    with recording(
        "fixed-margin-simulation", {**config, "config_sha256": sha256(CONFIG)}, output_root=OUTPUT
    ) as dest:
        simulate(config, dest)
