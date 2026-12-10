"""Audit fixed-margin DEAP results under observed-support and tilt stress tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from src.tasks.emotion.evaluation.margin_sensitivity import (
    cellwise_oscillation_bound,
    critical_oscillation,
    sensitivity_p,
    support_dimension,
)
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

CONFIG = Path("configs/emotion/deap_masked_margin.yaml")
OUTPUT = Path("runs/exp-012")
MODES = ("complete", "random", "score_dependent", "label_score_dependent")
MODELS = ("de_full_conditional", "ocular_muscular_conditional", "behavioral_conditional")


def masks(y, score, count, rng):
    order = np.argsort(np.abs(score).ravel(), kind="stable")
    discordant = np.argsort(((2 * y - 1) * score).ravel(), kind="stable")
    dropped = ([], rng.choice(y.size, count, replace=False), order[-count:], discordant[:count])
    for name, indices in zip(MODES, dropped, strict=True):
        mask = np.ones(y.size, dtype=bool)
        mask[np.asarray(indices, dtype=int)] = False
        yield name, mask.reshape(y.shape)


def evaluate(y, h, mask, groups, cfg, rng):
    scales = np.asarray(cfg["scales"])
    count = cfg["direction_draws"]
    observed = np.zeros(len(h))
    null = np.zeros((len(h), count))
    log_ratios = np.zeros((len(h), len(scales)))
    total_size = 0.0
    dim = active = 0
    per_cell_tilt = 0.0
    for group in groups:
        actual, observed_mask = y[group], mask[group]
        fiber = MarginFiber(actual, observed_mask)
        coeff = np.where(observed_mask, h[:, group], 0)
        draws = fiber.sample(count, rng)
        expected = fiber.cell_mean()
        observed += np.einsum("mij,ij->m", coeff, np.where(observed_mask, actual, 0) - expected)
        null += np.einsum("mij,dij->md", coeff, draws - expected)
        log_ratios += log_e(fiber, actual, scales[None, :, None, None] * coeff[:, None, :, :])
        variable = fiber.variable_cells()
        active += int(variable.sum())
        dim += support_dimension(variable)
        total_size += fiber.log_size
        per_cell_tilt += cellwise_oscillation_bound(actual, variable, 1.0)
    eps = 32 * np.finfo(float).eps * np.abs(h).sum(axis=(1, 2))
    p = (1 + (null >= (observed - eps)[:, None]).sum(axis=1)) / (1 + count)
    return total_size, dim, active, per_cell_tilt, mean_exp(log_ratios, axis=1), p, observed


def summarize(blocks, cfg, out):
    summaries, curves = [], []
    for key, group in blocks.groupby(["mask", "task", "model"], sort=False):
        name, task, model = key
        prefix = {"mask": name, "task": task, "model": model}
        p = group["p"].to_numpy()
        n_blocks = len(p)
        pmin = p.min()
        summaries.append(
            {
                **prefix,
                "blocks": n_blocks,
                "observed_cells": group["observed_cells"].sum(),
                "median_dimension": group["variable_dimension"].median(),
                "median_log_support": group["log_support"].median(),
                "e_mean": np.exp(mean_exp(group["log_e_mixed"])),
                "p_bonferroni": min(1, pmin * n_blocks),
                "critical_log_tilt_at_005": critical_oscillation(pmin, 0.05 / n_blocks),
            }
        )
        for osc in cfg["sensitivity_oscillations"]:
            adjusted = sensitivity_p(p, osc)
            curves.append(
                {
                    **prefix,
                    "oscillation": osc,
                    "p_bonferroni": min(1, n_blocks * adjusted.min()),
                }
            )
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "sensitivity.csv", index=False)


def run(source, out, cfg):
    verify(source)
    dump(out / "inputs.json", {source.name: sha256(source / "sha256.json")})
    rng = np.random.default_rng(cfg["seed"])
    blocks, selected_masks = [], {}
    model_names = load(source / "models.json")
    selected = [model_names.index(x) for x in MODELS]
    with np.load(source / "tables.npz") as data:
        for task in ("valence", "arousal"):
            for split in load(source / "splits.json"):
                cell = split["cell"]
                y = data[f"{task}_{cell}_labels"]
                h = data[f"{task}_{cell}_scores"][selected]
                groups = subgroup_indices(split["test_subject"])
                for name, mask in masks(y, h[1], cfg["drop_count"], rng):
                    selected_masks[f"{task}_{cell}_{name}"] = mask
                    log_support, dim, active, tilt, scores, p, obs = evaluate(
                        y, h, mask, groups, cfg, rng
                    )
                    for model, score, pvalue, direction in zip(MODELS, scores, p, obs, strict=True):
                        blocks.append(
                            {
                                "mask": name,
                                "task": task,
                                "cell": cell,
                                "model": model,
                                "observed_cells": int(mask.sum()),
                                "variable_cells": active,
                                "variable_dimension": dim,
                                "log_support": log_support,
                                "cellwise_oscillation_factor": tilt,
                                "log_e_mixed": score,
                                "p": pvalue,
                                "directional_stat": direction,
                            }
                        )
    frame = pd.DataFrame(blocks)
    frame.to_csv(out / "rectangles.csv", index=False)
    np.savez_compressed(out / "masks.npz", **selected_masks)
    summarize(frame, cfg, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "masked-margin",
        {**cfg, "config_sha256": sha256(CONFIG), "source": args.source.name},
        output_root=OUTPUT,
    ) as out:
        run(args.source, out, cfg)
