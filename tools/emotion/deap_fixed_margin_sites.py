"""Compare ordinary and site-stratified fixed-margin nulls."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import CONFIG, mean_exp, summarize

OUTPUT = Path("runs/exp-007")
SITE_BOUNDARY = 22
PRECISE_DRAWS = 99_999


def subgroup_indices(subjects):
    subject_ids = np.asarray(subjects)
    return [
        rows
        for rows in (
            np.flatnonzero(subject_ids < SITE_BOUNDARY),
            np.flatnonzero(subject_ids >= SITE_BOUNDARY),
        )
        if len(rows)
    ]


def simulate(cfg, out):
    rng = np.random.default_rng(cfg["simulation_seed"] + 11)
    n = cfg["simulation_draws"]
    representative = np.ones((4, 4), dtype=int) - np.eye(4, dtype=int)
    a = np.concatenate([representative, np.eye(4, dtype=int)], axis=1)
    y = np.concatenate([a, 1 - a], axis=0)
    whole = MarginFiber(y)
    site_a, site_b = MarginFiber(y[:4]), MarginFiber(y[4:])
    site_effect = (
        np.where(np.arange(8) < 4, 1.0, -1.0)[:, None]
        * (np.where(np.arange(8) < 4, 1.0, -1.0)[None, :])
    )
    noise = np.vstack([interaction(rng.normal(size=(4, 8))) for _ in range(2)])
    noise /= noise.std()
    scales = np.asarray(cfg["scales"])
    out_rows = []
    for truth, tilt in (("site_only", np.zeros_like(noise)), ("within_site_signal", 0.75 * noise)):
        sample = np.concatenate(
            [site_a.sample(n, rng, scores=tilt[:4]), site_b.sample(n, rng, scores=tilt[4:])],
            axis=1,
        )
        for candidate, h in (("site_only", site_effect), ("site_plus_signal", site_effect + noise)):
            observed = np.einsum("dij,ij->d", sample, h)
            z_whole = whole.log_partition(scales[:, None, None] * h)
            z_strata = site_a.log_partition(scales[:, None, None] * h[:4]) + site_b.log_partition(
                scales[:, None, None] * h[4:]
            )
            for null, z, log_size in (
                ("ordinary", z_whole, whole.log_size),
                ("site_stratified", z_strata, site_a.log_size + site_b.log_size),
            ):
                scores = mean_exp(observed[:, None] * scales - z + log_size, axis=1)
                out_rows.append(
                    {
                        "truth": truth,
                        "candidate": candidate,
                        "null": null,
                        "draws": n,
                        "log_fiber_size": log_size,
                        "rejection_rate_e20": (scores >= np.log(20)).mean(),
                        "mean_log_e": scores.mean(),
                        "log_mean_e": mean_exp(scores),
                    }
                )
    pd.DataFrame(out_rows).to_csv(out / "site_simulation.csv", index=False)


def exact_direction_recheck(y, h, groups, rng):
    pieces = [(MarginFiber(y[g]), interaction(h[g]), y[g]) for g in groups]
    observed = sum((h0 * y0).sum() for _, h0, y0 in pieces)
    tol = 32 * np.finfo(float).eps * sum(np.abs(h0).sum() for _, h0, _ in pieces)
    exceedances = 0
    for offset in range(0, PRECISE_DRAWS, 5000):
        n = min(5000, PRECISE_DRAWS - offset)
        simulated = sum(np.einsum("dij,ij->d", fiber.sample(n, rng), h0) for fiber, h0, _ in pieces)
        exceedances += int((simulated >= observed - tol).sum())
    return {
        "exceedances": exceedances,
        "draws": PRECISE_DRAWS,
        "p": (1 + exceedances) / (1 + PRECISE_DRAWS),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    args = parser.parse_args()
    source = args.whole_tables
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "site-fixed-margin",
        {**cfg, "config_sha256": sha256(CONFIG), "input_run": source.name},
        output_root=OUTPUT,
    ) as out:
        verify(source)
        dump(out / "inputs.json", {source.name: sha256(source / "sha256.json")})
        partitions = load(source / "splits.json")
        sites = {q["cell"]: subgroup_indices(q["test_subject"]) for q in partitions}
        predictions = {}
        with np.load(source / "tables.npz") as tables:
            for task in ("arousal", "valence"):
                for i in sites:
                    y, h = (tables[f"{task}_{i}_{key}"] for key in ("labels", "scores"))
                    predictions[task, i] = (y, h)
        dump(out / "site_counts.json", {i: [len(g) for g in groups] for i, groups in sites.items()})
        summarize(predictions, cfg, out, sites=sites)
        simulate(cfg, out)

        result = []
        rng = np.random.default_rng(cfg["direction_seed"] + 11)
        idx = load(source / "models.json").index("ocular_muscular_conditional")
        condition = "task == 'valence' and model == 'ocular_muscular_conditional'"
        initial = pd.read_csv(source / "rectangles.csv").query(condition)
        site_result = pd.read_csv(out / "rectangles.csv").query(condition)
        selected = int(initial.loc[initial["p_direction"].idxmin(), "cell"])
        y, table_scores = predictions["valence", selected]
        for label, block_df, groups in (
            ("ordinary", initial, [np.arange(len(y))]),
            ("site_stratified", site_result, sites[selected]),
        ):
            result.append(
                {
                    "null": label,
                    "original_extreme_cell": selected,
                    **exact_direction_recheck(y, table_scores[idx], groups, rng),
                    "next_lowest_p_on_remaining_cells": float(
                        block_df[block_df["cell"] != selected]["p_direction"].min()
                    ),
                }
            )
        pd.DataFrame(result).to_csv(out / "ocular_influence.csv", index=False)


if __name__ == "__main__":
    main()
