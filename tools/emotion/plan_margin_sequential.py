"""Compare fixed and anytime-valid fixed-margin evidence in prospective simulations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.margin_confidence import log_mean_exp
from tools.emotion.deap_diagnostic_run import dump, recording, verify
from tools.emotion.plan_margin_equivalence import source_templates

OUTPUT = Path("runs/exp-025")
SEED = 20261226
DRAWS = 2000
GRID = np.array([0, 0.125, 0.25, 0.5, 1])
LOOKS = (4, 8, 12, 20, 40, 60)
LEVEL = 0.025


def design(source, out):
    rng = np.random.default_rng(SEED)
    results = []
    for task in ("valence", "arousal"):
        templates = source_templates(source, task)
        for condition in ("null", "weak", "moderate", "latent_sign"):
            raw = np.zeros((DRAWS, len(GRID)))
            crossed = np.zeros((2, DRAWS), dtype=bool)
            for b in range(1, max(LOOKS) + 1):
                pieces, _, _, log_size = templates[(b - 1) % len(templates)]
                z = sum(f.log_partition(GRID[:, None, None] * h) for f, h in pieces)
                if condition == "latent_sign":
                    sampled = np.concatenate(
                        [
                            sum(
                                np.einsum(
                                    "dij,ij->d", f.sample(DRAWS // 2, rng, scores=sign * 0.5 * h), h
                                )
                                for f, h in pieces
                            )
                            for sign in (1, -1)
                        ]
                    )
                else:
                    strength = {"null": 0, "weak": 0.25, "moderate": 0.5}[condition]
                    sampled = sum(
                        np.einsum("dij,ij->d", f.sample(DRAWS, rng, scores=strength * h), h)
                        for f, h in pieces
                    )
                raw += sampled[:, None] * GRID - z + log_size
                evidence = log_mean_exp(raw, axis=1)
                for k, penalty in enumerate((0, 0.025)):
                    at_this_look = evidence - penalty * b >= -np.log(LEVEL)
                    crossed[k] |= at_this_look
                    if b in LOOKS:
                        results.append(
                            {
                                "task": task,
                                "condition": condition,
                                "rectangles": b,
                                "logrange_correction_per_block": penalty,
                                "trials": DRAWS,
                                "fixed_crossing_rate": at_this_look.mean(),
                                "anytime_crossing_rate": crossed[k].mean(),
                            }
                        )
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with recording(
        "margin-sequential",
        {"seed": SEED, "draws": DRAWS, "looks": LOOKS, "level": LEVEL, "scales": GRID.tolist()},
        output_root=OUTPUT,
    ) as out:
        verify(args.source)
        dump(out / "inputs.json", {args.source.name: sha256(args.source / "sha256.json")})
        design(args.source, out)
