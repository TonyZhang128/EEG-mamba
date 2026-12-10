"""Simulate prospective power under fixed margins and locked external predictors."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import CONFIG, mean_exp
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-009")
SEED = 20261211
DRAWS = 2000
SIZES = (2, 4, 8, 12, 20)
STRENGTHS = (0.0, 0.125, 0.25, 0.5, 0.75)
REJECTION = 40


def wilson(k, n, z=1.959964):
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def candidate_distribution(y, h, groups, scales, strengths, rng):
    pieces = [(MarginFiber(y[g]), interaction(h[g])) for g in groups]
    rms = np.sqrt(sum((piece**2).sum() for _, piece in pieces) / y.size)
    if rms <= 1e-12:
        raise ValueError("At least one test rectangle has no usable score variation")
    pieces = [(fiber, hc / rms) for fiber, hc in pieces]
    log_size = sum(fib.log_size for fib, _ in pieces)
    partition = sum(fib.log_partition(scales[:, None, None] * hc) for fib, hc in pieces)
    samples = []
    for contrast in strengths:
        stat = sum(
            np.einsum("dij,ij->d", fib.sample(DRAWS, rng, scores=contrast * hc), hc)
            for fib, hc in pieces
        )
        samples.append(stat[:, None] * scales - partition + log_size)
    return np.stack(samples)


def summarize(log_ratios, task, source_order, sizes, out_rows):
    # The last alternative is a shared latent sign. Every simulated cohort uses the
    # same latent sign across all rectangles, and the two directions are equiprobable.
    directions = np.arange(DRAWS) % 2 == 0
    latent = np.where(directions[None, :, None], log_ratios[-2], log_ratios[-1])
    conditions = list(zip(map(str, STRENGTHS), log_ratios[: len(STRENGTHS)], strict=True))
    conditions.append(("latent_shared_±0.5", latent))
    for scenario, ratios in conditions:
        for count in sizes:
            subset = ratios[source_order[:count]]
            averages = mean_exp(mean_exp(subset, axis=2), axis=0)
            joint = mean_exp(subset.sum(axis=0), axis=1)
            for method, values in (("e_average", averages), ("joint_mixture", joint)):
                n_reject = int((values >= np.log(REJECTION)).sum())
                lo, hi = wilson(n_reject, len(values))
                out_rows.append(
                    {
                        "task": task,
                        "scenario": scenario,
                        "test_blocks": count,
                        "method": method,
                        "draws": len(values),
                        "rejection_rate": n_reject / len(values),
                        "lo95_mc": lo,
                        "hi95_mc": hi,
                    }
                )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    sizes = (20, 24, 32, 40, 48, 60) if args.extended else SIZES
    cfg = yaml.safe_load(CONFIG.read_text())
    source = args.whole_tables
    with recording(
        "fixed-margin-power",
        {
            "scales": cfg["scales"],
            "seed": SEED,
            "draws": DRAWS,
            "study_blocks": sizes,
            "strengths": STRENGTHS,
            "threshold": REJECTION,
            "input_run": source.name,
        },
        output_root=OUTPUT,
    ) as out:
        verify(source)
        dump(out / "inputs.json", {source.name: sha256(source / "sha256.json")})
        names = load(source / "models.json")
        parts = load(source / "splits.json")
        rng = np.random.default_rng(SEED)
        repeats = max(sizes) // len(parts)
        templates = parts * repeats
        order = np.concatenate(
            [rng.permutation(len(parts)) + j * len(parts) for j in range(repeats)]
        )
        dump(out / "block_order.json", [templates[i]["cell"] for i in order])
        rows = []
        with np.load(source / "tables.npz") as data:
            for task in ("arousal", "valence"):
                arrays = []
                for part in templates:
                    k = part["cell"]
                    y = data[f"{task}_{k}_labels"]
                    h = data[f"{task}_{k}_scores"][names.index("de_full_conditional")]
                    groups = subgroup_indices(part["test_subject"])
                    arrays.append(
                        candidate_distribution(
                            y, h, groups, np.array(cfg["scales"]), [*STRENGTHS, 0.5, -0.5], rng
                        )
                    )
                summarize(np.stack(arrays, axis=1), task, order, sizes, rows)
        pd.DataFrame(rows).to_csv(out / "power.csv", index=False)


if __name__ == "__main__":
    main()
