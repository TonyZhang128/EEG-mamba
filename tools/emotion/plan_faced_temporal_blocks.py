"""Compare blinded stimulus designs for a nominal FACED-shaped validation cohort."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction, log_e
from tools.emotion.deap_diagnostic_run import recording
from tools.emotion.deap_fixed_margin import mean_exp

OUTPUT = Path("runs/exp-031")
SEED = 20261230
REPS = 100
SCALES = np.array([0.125, 0.25, 0.5, 1])


def score(y, h, panes):
    table = np.zeros(len(SCALES))
    entropy = 0.0
    for sr, vc in panes:
        key = np.ix_(sr, vc)
        labels = y[key]
        score = h[key]
        fiber = MarginFiber(labels)
        entropy += fiber.log_size
        table += log_e(fiber, labels, SCALES[:, None, None] * score)
    return float(mean_exp(table)), entropy


def run(out):
    rng = np.random.default_rng(SEED)
    n, m, k = 123, 28, 7
    families = np.repeat(np.arange(k), 4)
    s = np.array_split(rng.permutation(n), 16)
    mixed = list(product(s, np.array_split(rng.permutation(m), 4)))
    structured = list(product(s, np.array_split(np.arange(m), 7)))
    rows = []
    for i in range(REPS):
        main = 0.8 * rng.normal(size=(n, 1)) + 0.8 * rng.normal(size=(1, m))
        shared = rng.normal(size=(n, k))[:, families]
        signal = interaction(rng.normal(size=(n, m)))
        signal /= signal.std()
        h = 0.75 * shared + 0.66 * signal
        h = (h - h.mean()) / h.std()
        u = rng.random((n, m))
        for name, nuisance, beta in (
            ("additive_null", 0, 0),
            ("play_group_null", 1, 0),
            ("play_group_weak", 1, 0.25),
            ("play_group_moderate", 1, 0.5),
        ):
            y = (u < expit(main + nuisance * shared + beta * signal)).astype(int)
            for design, panes in (("mixed", mixed), ("fixed_play_groups", structured)):
                stat, entropy = score(y, h, panes)
                rows.append(
                    {
                        "case": name,
                        "replicate": i,
                        "design": design,
                        "rectangles": len(panes),
                        "log_e": stat,
                        "log_support": entropy,
                        "reject": stat >= np.log(40),
                    }
                )
    f = pd.DataFrame(rows)
    f.to_csv(out / "replicates.csv", index=False)
    (
        f.groupby(["case", "design"])[["rectangles", "log_e", "log_support", "reject"]]
        .mean()
        .reset_index()
        .to_csv(out / "summary.csv", index=False)
    )


if __name__ == "__main__":
    with recording(
        "faced-temporal-planning",
        {"seed": SEED, "repeats": REPS, "scales": SCALES.tolist()},
        output_root=OUTPUT,
    ) as out:
        run(out)
