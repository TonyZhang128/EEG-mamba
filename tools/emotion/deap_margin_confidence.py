"""Invert calibrated likelihood ratios for fixed DEAP score directions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.evaluation.margin_confidence import (
    DirectionalBlock,
    confidence_set,
    log_mean_exp,
)
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-018")
MODELS = (
    "de_full_conditional",
    "eegmamba_pretrained_conditional",
    "ocular_muscular_conditional",
    "behavioral_conditional",
)
ALPHA = 0.025
SCALES = [-1, -0.5, -0.25, 0, 0.25, 0.5, 1]


def evaluate(source, out):
    rows, blocks = [], []
    ids = load(source / "models.json")
    splits = load(source / "splits.json")
    with np.load(source / "tables.npz") as data:
        for task in ("valence", "arousal"):
            by_model = {name: [] for name in MODELS}
            for s in splits:
                cell = s["cell"]
                labels = data[f"{task}_{cell}_labels"]
                predict = data[f"{task}_{cell}_scores"]
                strata = subgroup_indices(s["test_subject"])
                y_blocks = [labels[g] for g in strata]
                fibers = [MarginFiber(y) for y in y_blocks]
                for model in MODELS:
                    h = predict[ids.index(model)]
                    centered = [interaction(h[g]) for g in strata]
                    rms = np.sqrt(sum(np.sum(q**2) for q in centered) / labels.size)
                    scaled = [q / rms for q in centered] if rms > 0 else centered
                    total = sum(np.sum(q * y) for q, y in zip(scaled, y_blocks, strict=True))
                    fitted = DirectionalBlock(list(zip(fibers, scaled, strict=True)), total, SCALES)
                    by_model[model].append(fitted)
                    blocks.append(
                        {
                            "task": task,
                            "cell": cell,
                            "model": model,
                            "prestandard_rms": rms,
                            "observed_score": total,
                            "log_mixture_ratio": fitted.log_mixture,
                        }
                    )
            for model, block_models in by_model.items():

                def log_e(beta, block_models=block_models):
                    return float(log_mean_exp([block.log_e(beta) for block in block_models]))

                result = confidence_set(log_e, alpha=ALPHA)
                lo, hi = result["lo"], result["hi"]
                practical = lo is not None and hi is not None and lo > -0.25 and hi < 0.25
                rows.append(
                    {
                        "task": task,
                        "model": model,
                        "log_e_zero": log_e(0),
                        "log_e_neg025": log_e(-0.25),
                        "log_e_pos025": log_e(0.25),
                        **result,
                        "supports_equivalence_025": practical,
                    }
                )
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(blocks).to_csv(out / "blocks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with recording(
        "margin-confidence", {"alpha": ALPHA, "scales": SCALES}, output_root=OUTPUT
    ) as out:
        verify(args.source)
        dump(out / "inputs.json", {args.source.name: sha256(args.source / "sha256.json")})
        evaluate(args.source, out)
