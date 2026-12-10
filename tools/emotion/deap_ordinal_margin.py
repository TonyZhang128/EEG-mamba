"""Evaluate binary and ordinal conditional direction on the same DEAP test cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from src.tasks.emotion.evaluation.ordinal_margin import OrdinalFiber
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-017")
SEED = 20261220
DRAWS = 3999
SCALES = np.array([0.125, 0.25, 0.5, 1.0])
MODELS = (
    "de_full_conditional",
    "eegmamba_pretrained_conditional",
    "ocular_muscular_conditional",
    "behavioral_conditional",
)


def compare(out, source):
    cache = load_deap_cache()
    rng = np.random.default_rng(SEED)
    splits = load(source / "splits.json")
    models = [load(source / "models.json").index(m) for m in MODELS]
    rows = []
    with np.load(source / "tables.npz") as archived:
        for block in splits:
            cell = block["cell"]
            subject = np.asarray(block["test_subject"])
            video = np.asarray(block["test_video"])
            groups = [
                rows
                for g in subgroup_indices(subject)
                for rows in np.array_split(g, (len(g) + 3) // 4)
            ]
            vids = np.array_split(np.arange(len(video)), (len(video) + 3) // 4)
            for task, axis in TASK_TO_INDEX.items():
                rating = cache.y[subject[:, None], video, axis]
                ordinal = (rating > 4).astype(int) + (rating > 6).astype(int)
                binary = archived[f"{task}_{cell}_labels"]
                np.testing.assert_array_equal(binary, rating > 5)
                score = archived[f"{task}_{cell}_scores"][models]
                for name, labels, Fiber in (
                    ("binary", binary, MarginFiber),
                    ("ordinal", ordinal, OrdinalFiber),
                ):
                    null = np.zeros((len(models), DRAWS))
                    observed = np.zeros(len(models))
                    ratios = np.zeros((len(models), len(SCALES)))
                    null_space = 0.0
                    atoms = 0
                    for s in groups:
                        for v in vids:
                            y = labels[s[:, None], v]
                            h = score[:, s[:, None], v]
                            fiber = Fiber(y)
                            null_space += fiber.log_size
                            atoms += fiber.log_size == 0
                            e = log_e(fiber, y, SCALES[None, :, None, None] * h[:, None])
                            ratios += e
                            null += np.einsum("kij,dij->kd", h, fiber.sample(DRAWS, rng))
                            observed += np.einsum("kij,ij->k", h, y)
                    p = (1 + (null >= (observed - 1e-12)[:, None]).sum(axis=1)) / (1 + DRAWS)
                    for model, ratios_row, pval in zip(MODELS, ratios, p, strict=True):
                        rows.append(
                            {
                                "task": task,
                                "model": model,
                                "endpoint": name,
                                "cell": cell,
                                "log_support": null_space,
                                "singleton_tiles": atoms,
                                "log_e": mean_exp(ratios_row),
                                "direction_p": pval,
                            }
                        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "blocks.csv", index=False)
    summary = []
    for (task, model, endpoint), f in frame.groupby(["task", "model", "endpoint"], sort=False):
        summary.append(
            {
                "task": task,
                "model": model,
                "endpoint": endpoint,
                "mean_log_support": f.log_support.mean(),
                "singleton_tiles": int(f.singleton_tiles.sum()),
                "combined_e": np.exp(mean_exp(f.log_e)),
                "direction_bonferroni": min(1.0, len(f) * f.direction_p.min()),
            }
        )
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


def simulation(out):
    rng = np.random.default_rng(SEED + 1)
    template = np.array([[0, 1, 2, 0], [1, 2, 0, 1], [2, 0, 1, 2], [0, 1, 2, 1]])
    fiber = OrdinalFiber(template)
    h = rng.standard_normal(template.shape)
    rows = []
    e_ref = fiber.log_partition(h)
    for strength in (0, 0.25, 0.5, 1):
        y = fiber.sample(5000, rng, scores=strength * h)
        scores = np.einsum("dij,ij->d", y, h)
        log_ratios = scores - e_ref + fiber.log_size
        rows.append(
            {
                "strength": strength,
                "true_log_support": fiber.log_size,
                "mean_e_against_fixed_h": np.exp(mean_exp(log_ratios)),
                "rejection_rate_e20": (log_ratios >= np.log(20)).mean(),
            }
        )
    pd.DataFrame(rows).to_csv(out / "simulation.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    with recording(
        "ordinal-margin",
        {"seed": SEED, "draws": DRAWS, "scales": SCALES.tolist()},
        output_root=OUTPUT,
    ) as out:
        verify(args.source)
        dump(out / "inputs.json", {args.source.name: sha256(args.source / "sha256.json")})
        simulation(out)
        compare(out, args.source)
