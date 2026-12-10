"""Global cross-fitted score test re-fitting the probe on every exact null draw."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, interaction
from tools.emotion.deap_conditional_eeg import extract_trial_views
from tools.emotion.deap_conditional_peripheral import read_trials
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin_power import wilson
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-010")
DIRECTION_SEED = 20261212
DIRECTION_DRAWS = 2999
POWER_DRAWS = 500
STRENGTHS = (0.0, 0.25, 0.5)
MODELS = ("de", "eegmamba", "ocular_muscular", "behavioral")


def block_masks(partitions):
    return np.array(
        [
            [
                set(inner["test_subject"]).issubset(outer["train_subject"])
                and set(inner["test_video"]).issubset(outer["train_video"])
                for inner in partitions
            ]
            for outer in partitions
        ],
        dtype=float,
    )


def block_statistics(residual_scores, precision, mask):
    """The exact closed-form refit statistic. Array axes are draw × block × feature."""
    weights = np.einsum("bk,dkf->dbf", mask, residual_scores, optimize=True)
    return np.einsum("dbf,dbf,bf->d", residual_scores, weights, precision, optimize=True)


def block_information(y, block):
    sites = subgroup_indices(block["test_subject"])
    return [(group, MarginFiber(y[group])) for group in sites]


def draw_labels(y, groups, size, rng, *, h=None, include_observed=False):
    mean = np.zeros(y.shape)
    sample = np.zeros((size, *y.shape), dtype=np.int8)
    for group, fiber in groups:
        mean[group] = fiber.cell_mean()
        alt = None if h is None else h[group]
        sample[:, group] = fiber.sample(size, rng, scores=alt)
    if include_observed:
        sample = np.concatenate([y[None], sample], axis=0)
    return sample - mean


def features_for(source, frozen):
    cache = load_deap_cache()
    labels = (cache.y > 5).astype(int)
    subjects, clips = labels.shape[:2]
    x = extract_trial_views(cache, subjects, clips)[0]
    with np.load(frozen / "embeddings.npz") as embeddings:
        y = embeddings["eegmamba_pretrained"]
    peripheral, _ = read_trials(cache)
    ocular = peripheral[:, :, :4, :].reshape(subjects, clips, -1)
    behavior = cache.y[..., [2, 3]]
    partitions = load(source / "splits.json")
    return (x, y, ocular, behavior), labels, partitions


def local_scores(features, residuals, partitions):
    n = len(partitions)
    all_scores = np.empty((len(residuals[0]), n, features.shape[-1]))
    precision = np.empty((n, features.shape[-1]))
    for pos, block in enumerate(partitions):
        subjects, videos, tr_s, tr_v = (
            np.asarray(block[key])
            for key in ("test_subject", "test_video", "train_subject", "train_video")
        )
        test_x = features[subjects[:, None], videos].reshape(-1, features.shape[-1])
        test_y = residuals[pos].reshape(len(residuals[pos]), -1)
        all_scores[:, pos] = test_y @ test_x
        train_var = features[tr_s[:, None], tr_v].var(axis=(0, 1), dtype=np.float64)
        floor = max(1e-12, 0.1 * train_var.mean())
        precision[pos] = 1 / (train_var + floor) / (len(tr_s) * len(tr_v))
    return all_scores, precision


def one_task(features, matrices, mask, partitions, rng, task, out_rows, sim_rows):
    groups = [block_information(y, b) for y, b in zip(matrices, partitions, strict=True)]
    residuals = [
        draw_labels(y, site, DIRECTION_DRAWS, rng, include_observed=True)
        for y, site in zip(matrices, groups, strict=True)
    ]
    null = {}
    for name, x in zip(MODELS, features, strict=True):
        u, precision = local_scores(x, residuals, partitions)
        statistic = block_statistics(u, precision, mask)
        p = ((statistic[1:] >= statistic[0]).sum() + 1) / len(statistic)
        out_rows.append(
            {
                "task": task,
                "model": name,
                "statistic": statistic[0],
                "null_mean": statistic[1:].mean(),
                "null_sd": statistic[1:].std(),
                "p": p,
                "draws": DIRECTION_DRAWS,
            }
        )
        null[name] = statistic
    x = features[0]
    direction = rng.standard_normal(x.shape[-1]) / np.maximum(x.std(axis=(0, 1)), 1e-12)
    tilts = []
    for block, strata in zip(partitions, groups, strict=True):
        s, v = np.asarray(block["test_subject"]), np.asarray(block["test_video"])
        h = np.einsum("ijd,d->ij", x[s[:, None], v], direction)
        for group, _ in strata:
            h[group] = interaction(h[group])
        rms = h.std()
        tilts.append(h / rms if rms > 0 else h)
    for strength in STRENGTHS:
        residuals = [
            draw_labels(y, site, POWER_DRAWS, rng, h=strength * h)
            for y, site, h in zip(matrices, groups, tilts, strict=True)
        ]
        u, precision = local_scores(x, residuals, partitions)
        statistic = block_statistics(u, precision, mask)
        n_exceed = (null["de"][1:, None] >= statistic).sum(axis=0)
        n_reject = int((((1 + n_exceed) / (1 + DIRECTION_DRAWS)) <= 0.025).sum())
        lo, hi = wilson(n_reject, POWER_DRAWS)
        sim_rows.append(
            {
                "task": task,
                "strength": strength,
                "test_hypotheses": POWER_DRAWS,
                "rejection_rate": n_reject / POWER_DRAWS,
                "lo95_mc": lo,
                "hi95_mc": hi,
            }
        )
    return null


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    sorted_adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(p)
    result[order] = sorted_adjusted
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    sources = (args.whole_tables, args.frozen)
    with recording(
        "global-fixed-margin",
        {
            "seed": DIRECTION_SEED,
            "direction_draws": DIRECTION_DRAWS,
            "power_draws": POWER_DRAWS,
            "strengths": STRENGTHS,
        },
        output_root=OUTPUT,
    ) as out:
        for source in sources:
            verify(source)
        dump(out / "inputs.json", {p.name: sha256(p / "sha256.json") for p in sources})
        if load(sources[0] / "data.json") != load(sources[1] / "data.json"):
            raise ValueError("Source runs used different datasets")
        features, labels, partitions = features_for(*sources)
        mask = block_masks(partitions)
        if not np.all(mask.sum(axis=1) == 12) or np.trace(mask) != 0:
            raise ValueError("Incorrect double-held-out block edges")
        np.save(out / "mask.npy", mask)
        rows, sims, distributions = [], [], {}
        rng = np.random.default_rng(DIRECTION_SEED)
        for task, dim in (("valence", 0), ("arousal", 1)):
            matrices = [
                labels[np.asarray(a["test_subject"])[:, None], np.asarray(a["test_video"]), dim]
                for a in partitions
            ]
            results = one_task(features, matrices, mask, partitions, rng, task, rows, sims)
            distributions.update({f"{task}_{name}": stats for name, stats in results.items()})
        result = pd.DataFrame(rows)
        result["p_holm"] = holm(result["p"])
        result.to_csv(out / "summary.csv", index=False)
        pd.DataFrame(sims).to_csv(out / "power.csv", index=False)
        np.savez_compressed(out / "null_statistics.npz", **distributions)


if __name__ == "__main__":
    main()
