"""Plan the sample geometry for a finite conditional equivalence study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.evaluation.margin_confidence import log_mean_exp
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-024")
SEED = 20261225
DRAWS = 800
LEVEL = 0.025
GRID = np.array([-1, -0.5, -0.25, 0, 0.25, 0.5, 1])
BOUNDS = np.array([0, -0.25, 0.25])
COUNTS = (20, 40, 60, 80, 100)


def source_templates(source, task):
    parts = load(source / "splits.json")
    names = load(source / "models.json")
    direction = names.index("de_full_conditional")
    templates = []
    with np.load(source / "tables.npz") as data:
        for block in parts:
            cell = block["cell"]
            y = data[f"{task}_{cell}_labels"]
            h = data[f"{task}_{cell}_scores"][direction]
            sites = subgroup_indices(block["test_subject"])
            features = [interaction(h[g]) for g in sites]
            rms = np.sqrt(sum((s * s).sum() for s in features) / y.size)
            pieces = [
                (MarginFiber(y[g]), f / max(rms, 1e-12))
                for g, f in zip(sites, features, strict=True)
            ]
            log_size = sum(f.log_size for f, _ in pieces)
            z_grid = sum(f.log_partition(GRID[:, None, None] * s) for f, s in pieces)
            z_bounds = sum(f.log_partition(BOUNDS[:, None, None] * s) for f, s in pieces)
            templates.append((pieces, z_grid, z_bounds, log_size))
    return templates


def planning(source, out):
    rng = np.random.default_rng(SEED)
    results = []
    for task in ("valence", "arousal"):
        templates = source_templates(source, task)
        for truth in (0, 0.25):
            numerator = np.zeros((DRAWS, len(GRID)))
            denominator = np.zeros((DRAWS, len(BOUNDS)))
            for b in range(1, max(COUNTS) + 1):
                pieces, z_grid, z_bounds, log_size = templates[(b - 1) % len(templates)]
                value = sum(
                    np.einsum("dij,ij->d", f.sample(DRAWS, rng, scores=truth * h), h)
                    for f, h in pieces
                )
                numerator += value[:, None] * GRID - z_grid + log_size
                denominator += value[:, None] * BOUNDS - z_bounds + log_size
                if b not in COUNTS:
                    continue
                for alternative, mixture in (
                    ("zero", numerator[:, 3]),
                    ("symmetric_mixture", log_mean_exp(numerator, axis=1)),
                ):
                    for tilt in (0, 0.025):
                        corrected = mixture[:, None] - denominator - tilt * b
                        includes_zero = corrected[:, 0] < -np.log(LEVEL)
                        both_excluded = (corrected[:, 1:] >= -np.log(LEVEL)).all(axis=1)
                        results.append(
                            {
                                "task": task,
                                "true_beta": truth,
                                "rectangles": b,
                                "alternative": alternative,
                                "tilt_per_block": tilt,
                                "draws": DRAWS,
                                "equivalence_rate": (includes_zero & both_excluded).mean(),
                            }
                        )
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with recording(
        "margin-equivalence",
        {"seed": SEED, "draws": DRAWS, "counts": COUNTS, "mixture": GRID.tolist(), "level": LEVEL},
        output_root=OUTPUT,
    ) as out:
        verify(args.source)
        dump(out / "inputs.json", {args.source.name: sha256(args.source / "sha256.json")})
        planning(args.source, out)
