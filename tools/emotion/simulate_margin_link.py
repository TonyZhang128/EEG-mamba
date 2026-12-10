"""Stress-test binary conditional inference under latent-link misspecification."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, log_ndtr, logit

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.evaluation.margin_sensitivity import sensitivity_p
from tools.emotion.deap_diagnostic_run import recording
from tools.emotion.deap_fixed_margin_power import wilson

OUTPUT = Path("runs/exp-016")
SEED = 20261219
NULL_DRAWS = 9999
TRIAL_DRAWS = 10000
ALPHA = 0.05


def observed_logit(eta, mechanism):
    if mechanism == "logistic":
        return eta
    if mechanism == "probit":
        return log_ndtr(eta) - log_ndtr(-eta)
    error = {"flip_010": 0.1, "flip_020": 0.2}[mechanism]
    return logit(error + (1 - 2 * error) * expit(eta))


def rank_p(outcomes, reference, score, fuel):
    a = np.einsum("dij,ij->d", outcomes, score)
    b = np.sort(np.einsum("dij,ij->d", reference, score))
    tolerance = 32 * np.finfo(float).eps * np.abs(score).sum()
    count = len(b) - np.searchsorted(b, a - tolerance, side="left")
    return (count + 1) / (fuel + 1)


def draw_statistics(fiber, rng, truth, score):
    uniform = fiber.sample(NULL_DRAWS, rng)
    oracle = fiber.sample(NULL_DRAWS, rng, scores=truth)
    cases = fiber.sample(TRIAL_DRAWS, rng, scores=truth)
    p_uniform = rank_p(cases, uniform, score, NULL_DRAWS)
    p_oracle = rank_p(cases, oracle, score, NULL_DRAWS)
    lower, upper = fiber.score_range(truth)
    tilt = max(0.0, upper - lower)
    return tilt, (
        ("uniform", p_uniform),
        ("oracle", p_oracle),
        ("tilt_upper", sensitivity_p(p_uniform, tilt)),
    )


def run(out):
    rng = np.random.default_rng(SEED)
    rows = []
    for n, amplitude in product((4, 8), (1.0, 2.5)):
        template = np.indices((n, n)).sum(axis=0) % 2
        fiber = MarginFiber(template)
        axis = np.linspace(-1, 1, n)
        eta = 0.7 + amplitude * (axis[:, None] + 0.55 * axis[None])
        zero_direction = interaction(rng.normal(size=(n, n)))
        for mechanism in ("logistic", "probit", "flip_010", "flip_020"):
            truth = observed_logit(eta, mechanism)
            interaction_truth = interaction(truth)
            std = interaction_truth.std()
            score = interaction_truth / std if std > 1e-12 else zero_direction
            tilt, outcomes = draw_statistics(fiber, rng, truth, score)
            for test, p in outcomes:
                rejected = int((p <= ALPHA).sum())
                rows.append(
                    {
                        "size": n,
                        "amplitude": amplitude,
                        "mechanism": mechanism,
                        "test": test,
                        "observed_interaction_sd": std,
                        "log_tilt_range": tilt,
                        "rejection_rate": rejected / TRIAL_DRAWS,
                        "lo95_mc": wilson(rejected, TRIAL_DRAWS)[0],
                        "hi95_mc": wilson(rejected, TRIAL_DRAWS)[1],
                    }
                )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    with recording(
        "margin-link",
        {"seed": SEED, "reference_draws": NULL_DRAWS, "trial_draws": TRIAL_DRAWS, "alpha": ALPHA},
        output_root=OUTPUT,
    ) as dest:
        run(dest)
