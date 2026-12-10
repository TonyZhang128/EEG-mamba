"""Calibrate the observed-data null under controlled dropout mechanisms."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.evaluation.margin_sensitivity import (
    sensitivity_p,
    sharp_cellwise_oscillation,
)
from tools.emotion.deap_diagnostic_run import recording

OUTPUT = Path("runs/exp-027")
SEED = 20261227
REPS = 500
DRAWS = 999
KINDS = {
    "mcar": (0, 0),
    "score_only": (0.60, 0),
    "label_score_075": (0.60, 0.75),
    "label_score_150": (0.60, 1.5),
}


def rank(y, h, draws):
    actual = np.sum(y * h)
    margin = 32 * np.finfo(float).eps * np.abs(h).sum()
    ref = np.einsum("dij,ij->d", draws, h)
    return (1 + (ref >= actual - margin).sum()) / (1 + len(draws))


def study(out):
    rng = np.random.default_rng(SEED)
    h = interaction(rng.normal(size=(8, 8)))
    h /= h.std()
    rows = []
    for kind, (by_score, by_label) in KINDS.items():
        h0 = expit(1.35 + by_score * h - by_label * h)
        h1 = expit(1.35 + by_score * h + by_label * h)
        tilt = np.log(h1) - np.log(h0)
        for i in range(REPS):
            nuisance = 1.1 * rng.normal(size=(8, 1)) + 1.1 * rng.normal(size=(1, 8))
            y = (rng.random((8, 8)) < expit(nuisance)).astype(int)
            mask = rng.random((8, 8)) < np.where(y, h1, h0)
            fiber = MarginFiber(y, mask)
            h_obs = np.where(mask, h, 0)
            observed = np.where(mask, y, 0)
            p0 = rank(observed, h_obs, fiber.sample(DRAWS, rng))
            p1 = rank(observed, h_obs, fiber.sample(DRAWS, rng, scores=tilt))
            q_min, q_max = fiber.score_range(tilt)
            osc = q_max - q_min
            bounds = sharp_cellwise_oscillation(y, mask, np.abs(tilt))
            if osc > bounds + 1e-9:
                raise RuntimeError("True tilt exceeded the sharp box constraint")
            for strategy, p in (
                ("uniform", p0),
                ("oracle", p1),
                ("direction_range", sensitivity_p(p0, osc)),
                ("cellwise_range", sensitivity_p(p0, bounds)),
            ):
                rows.append(
                    {
                        "mechanism": kind,
                        "replicate": i,
                        "method": strategy,
                        "p": p,
                        "cells": mask.sum(),
                        "log_support": fiber.log_size,
                        "actual_oscillation": osc,
                        "box_oscillation": bounds,
                        "reject": p <= 0.05,
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "replicates.csv", index=False)
    (
        frame.groupby(["mechanism", "method"])[
            ["cells", "log_support", "actual_oscillation", "box_oscillation", "reject"]
        ]
        .mean()
        .reset_index()
        .to_csv(out / "summary.csv", index=False)
    )


if __name__ == "__main__":
    with recording(
        "conditional-dropout",
        {"seed": SEED, "replicates": REPS, "draws": DRAWS, "mechanisms": KINDS},
        output_root=OUTPUT,
    ) as out:
        study(out)
