"""Quantify sensitivity to within-playback state changes in cohort planning."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.tasks.emotion.evaluation.fixed_margin import interaction
from tools.emotion.deap_diagnostic_run import recording
from tools.emotion.plan_faced_temporal_blocks import score

OUTPUT = Path("runs/exp-032")
SEED = 20261231
REPS = 80


def run(out):
    rng = np.random.default_rng(SEED)
    n, m = 123, 28
    clips = np.arange(m)
    rows = np.array_split(rng.permutation(n), 16)
    designs = {
        "four_per_group": list(product(rows, np.array_split(clips, 7))),
        "two_per_half": list(product(rows, np.array_split(clips, 14))),
    }
    step = np.tile([-1, -1, 1, 1], 7)
    ramp = np.tile([-1, -1 / 3, 1 / 3, 1], 7)
    results = []
    for i in range(REPS):
        baseline = 0.8 * rng.normal(size=(n, 1)) + 0.8 * rng.normal(size=(1, m))
        family = rng.normal(size=(n, 7))[:, clips // 4]
        coefficient = rng.normal(size=(n, 7))[:, clips // 4]
        true_cell = interaction(rng.standard_normal((n, m)))
        true_cell /= true_cell.std()
        noise = rng.random((n, m))
        for regime, mode in (("step", step), ("ramp", ramp)):
            drift = coefficient * mode
            h = 0.8 * drift + 0.6 * true_cell
            h = (h - h.mean()) / h.std()
            for beta in (0, 0.5):
                y = (noise < expit(baseline + family + 0.9 * drift + beta * true_cell)).astype(int)
                for name, panes in designs.items():
                    e, info = score(y, h, panes)
                    results.append(
                        {
                            "regime": regime,
                            "true_beta": beta,
                            "design": name,
                            "replicate": i,
                            "rectangles": len(panes),
                            "log_e": e,
                            "log_support": info,
                            "reject": e >= np.log(40),
                        }
                    )
    f = pd.DataFrame(results)
    f.to_csv(out / "replicates.csv", index=False)
    (
        f.groupby(["regime", "true_beta", "design"])[["log_e", "log_support", "reject"]]
        .mean()
        .reset_index()
        .to_csv(out / "summary.csv", index=False)
    )


if __name__ == "__main__":
    with recording(
        "faced-within-block", {"seed": SEED, "repeats": REPS}, output_root=OUTPUT
    ) as out:
        run(out)
