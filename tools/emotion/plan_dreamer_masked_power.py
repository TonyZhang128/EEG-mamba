"""Conditional power planning for DREAMER-sized grids with a locked DEAP probe."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from src.tasks.emotion.evaluation.margin_sensitivity import observed_interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp
from tools.emotion.evaluate_dreamer_locked import run_scores
from tools.emotion.freeze_deap_transfer_probe import trial_features

OUTPUT = Path("runs/exp-019")
SEED = 20261221
TEMPLATES = 12
DRAWS = 500
STRENGTHS = (0, 0.25, 0.5, 0.75)
MASKS = ("complete", "random_75")


def contribute(labels, score, mask, scales, rng, *, projection):
    fiber = MarginFiber(labels, mask)
    padded = np.where(mask, score, 0)
    shifted = (
        observed_interaction(padded, mask) if projection else np.where(mask, interaction(padded), 0)
    )
    rms = np.sqrt((shifted**2).sum() / max(1, mask.sum()))
    normalized = shifted / rms if rms > 1e-12 else shifted
    raw_z = fiber.log_partition(scales[:, None, None] * shifted)
    norm_z = fiber.log_partition(scales[:, None, None] * normalized)
    scenarios = []
    for truth in STRENGTHS:
        simulated = fiber.sample(DRAWS, rng, scores=truth * normalized)
        raw = np.einsum("tij,ij->t", simulated, shifted)
        norm = np.einsum("tij,ij->t", simulated, normalized)
        ratios = np.stack(
            [
                raw[:, None] * scales - raw_z + fiber.log_size,
                norm[:, None] * scales - norm_z + fiber.log_size,
            ]
        )
        scenarios.append(ratios)
    return np.stack(scenarios), fiber.log_size, rms


def run(source, out, *, projection):
    verify(source)
    cfg = load(source / "config.json")
    scales = np.asarray(cfg["scales"])
    cache = load_deap_cache()
    n_people, n_videos = cache.y.shape[:2]
    channels = [cache.meta["channels"].index(ch) for ch in cfg["channels"]]
    sample = np.stack(
        [trial_features(cache.x[s, v, channels], cfg) for s, v in np.ndindex((n_people, n_videos))]
    ).reshape(n_people, n_videos, -1)
    with np.load(source / "frozen_probe.npz") as candidate:
        modeled = run_scores(sample, candidate)
    y = (cache.y > cfg["deap_threshold"]).astype(int)
    rng = np.random.default_rng(SEED)
    results, metadata = [], []
    for k in range(TEMPLATES):
        selected_people = rng.choice(n_people, 23, replace=False)
        selected_videos = rng.choice(n_videos, 18, replace=False)
        layout = np.random.default_rng(cfg["split_seed"])
        s_parts = np.array_split(layout.permutation(selected_people), 3)
        v_parts = np.array_split(layout.permutation(selected_videos), 3)
        for task, d in (("valence", 0), ("arousal", 1)):
            for condition in MASKS:
                all_ratios = []
                for s in s_parts:
                    for v in v_parts:
                        key = (s[:, None], v, d)
                        binary, score = y[key], modeled[key]
                        mask = np.ones(binary.shape, dtype=bool)
                        if condition == "random_75":
                            mask.flat[
                                rng.choice(mask.size, round(mask.size / 4), replace=False)
                            ] = False
                        values, entropy, rms = contribute(
                            binary, score, mask, scales, rng, projection=projection
                        )
                        all_ratios.append(values)
                        metadata.append(
                            {
                                "template": k,
                                "task": task,
                                "mask": condition,
                                "cells": mask.sum(),
                                "score_rms": rms,
                                "log_support": entropy,
                            }
                        )
                all_blocks = np.stack(all_ratios)  # block × strength × scale_type × draw × scale
                joint = mean_exp(all_blocks.sum(axis=0), axis=-1)
                average = mean_exp(mean_exp(all_blocks, axis=-1), axis=0)
                bound = np.log(1 / cfg["alpha_per_task"])
                for j, truth in enumerate(STRENGTHS):
                    for scale_index, standardization in enumerate(("frozen_raw", "unsupervised_rms")):
                        for method, ratio in (("joint", joint), ("mean", average)):
                            results.append(
                                {
                                    "template": k,
                                    "task": task,
                                    "mask": condition,
                                    "strength": truth,
                                    "score_scale": standardization,
                                    "aggregation": method,
                                    "rejection_rate": (ratio[j, scale_index] >= bound).mean(),
                                }
                            )
    table = pd.DataFrame(results)
    table.to_csv(out / "templates.csv", index=False)
    pd.DataFrame(metadata).to_csv(out / "geometry.csv", index=False)
    (
        table.drop(columns="template")
        .groupby(["task", "mask", "strength", "score_scale", "aggregation"])
        .mean()
        .reset_index()
        .to_csv(out / "summary.csv", index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--projection", action="store_true")
    args = parser.parse_args()
    with recording(
        "dreamer-masked-power",
        {"seed": SEED, "templates": TEMPLATES, "draws": DRAWS, "projection": args.projection},
        output_root=Path("runs/exp-020") if args.projection else OUTPUT,
    ) as out:
        dump(out / "inputs.json", {args.source.name: sha256(args.source / "sha256.json")})
        run(args.source, out, projection=args.projection)
