"""Contrast replicated-rating measurement models without changing EEG outcomes."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binom

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from tools.emotion.deap_diagnostic_run import recording
from tools.emotion.simulate_margin_link import rank_p

OUTPUT = Path("runs/exp-028")
SEED = 20261228
DRAWS = 9999


def model(eta, replicates, case):
    needed = replicates // 2 + 1
    base = expit(eta)
    if case == "stable_label_with_flip":
        error = binom.sf(needed - 1, replicates, 0.15)
        return logit(error + (1 - 2 * error) * base), float(error)
    return binom.logsf(needed - 1, replicates, base) - binom.logcdf(
        needed - 1, replicates, base
    ), None


def run(out):
    rng = np.random.default_rng(SEED)
    axis = np.linspace(-1, 1, 8)
    eta = 0.7 + 2.5 * (axis[:, None] + 0.55 * axis[None, :])
    template = np.indices((8, 8)).sum(axis=0) % 2
    support = MarginFiber(template)
    null = support.sample(DRAWS, rng)
    fallback = interaction(rng.standard_normal((8, 8)))
    rows = []
    for case in ("stable_label_with_flip", "independent_sessions"):
        for repeat in (1, 3, 5, 7):
            truth, flip = model(eta, repeat, case)
            h = interaction(truth)
            std = h.std()
            direction = h / std if std > 1e-12 else fallback
            alternative = support.sample(DRAWS, rng, scores=truth)
            correct = support.sample(DRAWS, rng, scores=truth)
            raw_p = rank_p(alternative, null, direction, DRAWS)
            exact_p = rank_p(alternative, correct, direction, DRAWS)
            lower, upper = support.score_range(truth)
            rows.append(
                {
                    "case": case,
                    "repeats": repeat,
                    "effective_flip": flip,
                    "interact_sd": std,
                    "logrange": upper - lower,
                    "uniform_reject": (raw_p <= 0.05).mean(),
                    "oracle_reject": (exact_p <= 0.05).mean(),
                }
            )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    with recording("repeated-ratings", {"seed": SEED, "draws": DRAWS}, output_root=OUTPUT) as out:
        run(out)
