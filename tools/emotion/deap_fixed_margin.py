"""Re-evaluate held-out DEAP scores on whole fixed-margin tables."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from scipy.special import logsumexp

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction, log_e
from tools.emotion.deap_conditional_controls import scores
from tools.emotion.deap_conditional_eeg import CONFIG as CONDITIONAL_CONFIG
from tools.emotion.deap_conditional_eeg import extract_trial_views
from tools.emotion.deap_conditional_peripheral import read_trials
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify

CONFIG = Path("configs/emotion/deap_fixed_margin.yaml")
OUTPUT = Path("runs/exp-006")
MODELS = (
    "de_full_conditional",
    "de_full_pointwise",
    "eegmamba_pretrained_conditional",
    "eegmamba_random_conditional",
    "ocular_muscular_conditional",
    "autonomic_conditional",
    "behavioral_conditional",
    "additive_control",
)


def mean_exp(logs, axis=None):
    logs = np.asarray(logs)
    size = logs.size if axis is None else logs.shape[axis]
    return logsumexp(logs, axis=axis) - np.log(size)


def check_inputs(runs, out):
    fingerprints = {}
    split = load(runs[0] / "splits.json")
    fingerprints_by_dataset = []
    for run in runs:
        verify(run)
        if load(run / "splits.json") != split:
            raise ValueError("Input runs use different splits")
        fingerprints[run.name] = sha256(run / "sha256.json")
        fingerprints_by_dataset.append(load(run / "data.json"))
    if any(x != fingerprints_by_dataset[0] for x in fingerprints_by_dataset):
        raise ValueError("Input runs use different DEAP data")
    if len(split) != 20:
        raise ValueError("Expected the 20 prespecified test rectangles")
    dump(out / "input_runs.json", fingerprints)
    dump(out / "splits.json", split)
    return split


def model_scores(spectral, frozen, peripheral, split, cache, cfg):
    n_s, n_v = cache.y.shape[:2]
    de = extract_trial_views(cache, n_s, n_v)[0]
    with np.load(frozen / "embeddings.npz") as data:
        pretrained = data["eegmamba_pretrained"]
        random = data["eegmamba_random"]
    raw, _ = read_trials(cache)
    ocular, autonomic = [x.reshape(n_s, n_v, -1) for x in np.split(raw, 2, axis=-2)]
    datasets = (de, de, pretrained, random, ocular, autonomic)
    ratings = cache.y[..., [2, 3]]
    labels = (cache.y > 5).astype(int)
    weights = {}
    for run in (spectral, frozen, peripheral):
        with np.load(run / "linear_models.npz") as data:
            weights.update(dict(data))
    predictions = {}
    coverage = np.zeros((n_s, n_v), dtype=int)
    for block in split:
        cell = block["cell"]
        tr_s, tr_v, te_s, te_v = (
            np.array(block[name])
            for name in ("train_subject", "train_video", "test_subject", "test_video")
        )
        if np.intersect1d(tr_s, te_s).size or np.intersect1d(tr_v, te_v).size:
            raise ValueError("An outer training axis overlaps the test axis")
        coverage[np.ix_(te_s, te_v)] += 1
        for task, index in TASK_TO_INDEX.items():
            y = labels[tr_s[:, None], tr_v, index]
            observed = labels[te_s[:, None], te_v, index]
            h = []
            for name, x in zip(MODELS[:6], datasets, strict=True):
                w = weights[f"{cell}_{task}_{name}"]
                h.append(np.einsum("svd,d->sv", x[te_s[:, None], te_v], w[:-1]) + w[-1])
            h.append(
                scores(
                    ratings[tr_s[:, None], tr_v],
                    ratings[te_s[:, None], te_v],
                    y,
                    cfg["ridge"],
                    conditional=True,
                )
            )
            h.append(np.arange(len(te_s))[:, None] + np.arange(len(te_v))[None, :])
            predictions[task, cell] = observed, np.stack(h)
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    return predictions


def table_statistics(y, raw, scales, n_draws, rng, *, strata=None):
    groups = [np.arange(len(y))] if strata is None else strata
    log_e_by_scale = np.zeros((len(raw), len(scales)))
    observed = np.zeros(len(raw))
    simulated = np.zeros((len(raw), n_draws))
    tolerance = np.zeros(len(raw))
    log_size = 0.0
    for group in groups:
        fiber = MarginFiber(y[group])
        centered = interaction(raw[:, group, :])
        observed += np.einsum("kij,ij->k", centered, y[group])
        matrix = fiber.sample(n_draws, rng)
        simulated += np.einsum("kij,dij->kd", centered, matrix)
        tolerance += 32 * np.finfo(float).eps * np.abs(centered).sum(axis=(1, 2))
        log_e_by_scale += log_e(
            fiber, y[group], scales[None, :, None, None] * centered[:, None, :, :]
        )
        log_size += fiber.log_size
    p = (1 + (simulated >= (observed - tolerance)[:, None]).sum(axis=1)) / (1 + n_draws)
    return log_size, log_e_by_scale, p, observed, simulated.std(axis=1)


def summarize(predictions, cfg, out, *, sites=None):
    rng = np.random.default_rng(cfg["direction_seed"])
    scales = np.asarray(cfg["scales"])
    rows = []
    for (task, cell), (y, raw) in sorted(predictions.items()):
        start = perf_counter()
        strata = None if sites is None else sites[cell]
        log_size, log_e_by_scale, p, observed, sd_null = table_statistics(
            y, raw, scales, cfg["direction_draws"], rng, strata=strata
        )
        mixed = mean_exp(log_e_by_scale, axis=1)
        duration = perf_counter() - start
        for model, e, raw_e, p_direction, stat, sd in zip(
            MODELS, mixed, log_e_by_scale[:, -1], p, observed, sd_null, strict=True
        ):
            rows.append(
                {
                    "cell": cell,
                    "task": task,
                    "model": model,
                    "log_fiber_size": log_size,
                    "log_e_raw": raw_e,
                    "log_e_mixed": e,
                    "p_direction": p_direction,
                    "null_direction_sd": sd,
                    "observed_direction": stat,
                    "seconds": duration,
                }
            )
    blocks = pd.DataFrame(rows)
    blocks.to_csv(out / "rectangles.csv", index=False)
    summary = []
    for (task, model), group in blocks.groupby(["task", "model"], sort=False):
        summary.append(
            {
                "task": task,
                "model": model,
                "rectangles": len(group),
                "mean_log_gain": group["log_e_raw"].mean(),
                "combined_e_raw": np.exp(mean_exp(group["log_e_raw"])),
                "combined_e_mixed": np.exp(mean_exp(group["log_e_mixed"])),
                "direction_bonferroni_p": min(1.0, group["p_direction"].min() * len(group)),
                "best_rectangle_e_mixed": np.exp(group["log_e_mixed"].max()),
            }
        )
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"Scored {len(predictions)} held-out tables for {len(MODELS)} fixed models.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("spectral", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("peripheral", type=Path)
    args = parser.parse_args()
    inputs = (args.spectral, args.frozen, args.peripheral)
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "fixed-margin-deap", {**cfg, "config_sha256": sha256(CONFIG)}, output_root=OUTPUT
    ) as out:
        split = check_inputs(inputs, out)
        cache = load_deap_cache()
        conditional_cfg = yaml.safe_load(CONDITIONAL_CONFIG.read_text())
        predictions = model_scores(*inputs, split, cache, conditional_cfg)
        np.savez_compressed(
            out / "tables.npz",
            **{
                f"{task}_{cell}_labels": target for (task, cell), (target, _) in predictions.items()
            },
            **{f"{task}_{cell}_scores": h for (task, cell), (_, h) in predictions.items()},
        )
        dump(out / "models.json", MODELS)
        summarize(predictions, cfg, out)


if __name__ == "__main__":
    main()
