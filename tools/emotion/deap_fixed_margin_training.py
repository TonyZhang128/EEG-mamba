"""Compare conditional-training objectives on identical whole-table evaluation."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from src.tasks.emotion.models.deap_conditional import difference, fit_trial_logit, quartets
from src.tasks.emotion.models.fixed_margin_probe import fit_tile_probe
from tools.emotion.deap_conditional_eeg import CONFIG as CONDITIONAL_CONFIG
from tools.emotion.deap_conditional_eeg import extract_trial_views
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import CONFIG, mean_exp, table_statistics
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-008")
TILE_SEED = 20261209
SIMULATION_SEED = 20261210
REPLICATES = 12
MODELS = ("pointwise", "quartet", "exact_tiles")


def standardize(training, test):
    scaler = StandardScaler().fit(training.reshape(-1, training.shape[-1]))
    train, heldout = (
        scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape) for x in (training, test)
    )
    return train, heldout, scaler


def synthetic_logits(x, trial, y, rng, ridge):
    train, test, _ = standardize(x, trial)
    idx, label = quartets(y)
    n = train.shape[-1]
    w, b = fit_trial_logit(train.reshape(-1, n), y.ravel(), ridge, intercept=True)
    wc, _ = fit_trial_logit(difference(train, idx), label, ridge, intercept=False)
    wt, _ = fit_tile_probe(train, y, rng, ridge)
    return (
        np.einsum("ijm,km->kij", test, np.stack([w, wc, wt])) + np.array([b, 0, 0])[:, None, None]
    )


def simulate(scales, ridge, out):
    rng = np.random.default_rng(SIMULATION_SEED)
    rows = []
    for rep in range(REPLICATES):
        p, v, d = 32, 40, 8
        s_main, v_main = rng.normal(size=(p, d)), rng.normal(size=(v, d))
        z = rng.normal(size=(p, v, d))
        x = s_main[:, None, :] + v_main[None, :, :] + z
        nuisance = 2.0 * s_main[:, 0, None] - 2.0 * v_main[:, 1]
        uniform = rng.random((p, v))
        for strength in (0.0, 0.5, 1.0):
            y = (
                uniform < expit(nuisance + (strength / np.sqrt(2)) * (z[..., 0] + z[..., 2]))
            ).astype(int)
            target = y[24:, 32:]
            h = synthetic_logits(
                x[:24, :32], x[24:, 32:], y[:24, :32], np.random.default_rng(TILE_SEED + rep), ridge
            )
            fiber = MarginFiber(target)
            result = log_e(fiber, target, scales[None, :, None, None] * h[:, None])
            for model, ratio in zip(MODELS, result, strict=True):
                rows.append(
                    {
                        "replicate": rep,
                        "signal_strength": strength,
                        "model": model,
                        "log_e_raw": ratio[-1],
                        "log_e_mixed": mean_exp(ratio),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "simulation.csv", index=False)


def real_data(source, cfg, ridge, out):
    cache = load_deap_cache()
    subject_count, video_count = cache.y.shape[:2]
    x = extract_trial_views(cache, subject_count, video_count)[0]
    y = (cache.y > 5).astype(int)
    rng = np.random.default_rng(cfg["direction_seed"])
    scales = np.array(cfg["scales"])
    partitions = load(source / "splits.json")
    names = load(source / "models.json")
    indices = [names.index(name) for name in ("de_full_pointwise", "de_full_conditional")]
    rows, training = [], []
    coefficients = {}
    with np.load(source / "tables.npz") as tables:
        for cell in partitions:
            k = cell["cell"]
            s, v, ts, tv = (
                np.asarray(cell[name])
                for name in ("train_subject", "train_video", "test_subject", "test_video")
            )
            train, test, scaler = standardize(x[s[:, None], v], x[ts[:, None], tv])
            for task, axis in TASK_TO_INDEX.items():
                w, stats = fit_tile_probe(
                    train, y[s[:, None], v, axis], np.random.default_rng(TILE_SEED + k), ridge
                )
                training.append({"cell": k, "task": task, **stats})
                raw_weight = w / scaler.scale_
                coefficients[f"{task}_{k}"] = np.r_[raw_weight, -raw_weight @ scaler.mean_]
                target = tables[f"{task}_{k}_labels"]
                original = tables[f"{task}_{k}_scores"][indices]
                new = np.einsum("ijd,d->ij", test, w)
                h = np.concatenate([original, new[None]], axis=0)
                for protocol, strata in (
                    ("ordinary", None),
                    ("site_stratified", subgroup_indices(ts)),
                ):
                    entropy, e, p, _, _ = table_statistics(
                        target, h, scales, cfg["direction_draws"], rng, strata=strata
                    )
                    for model, ratio, directional in zip(MODELS, e, p, strict=True):
                        rows.append(
                            {
                                "null": protocol,
                                "task": task,
                                "cell": k,
                                "model": model,
                                "log_e_raw": ratio[-1],
                                "log_e_mixed": mean_exp(ratio),
                                "p_direction": directional,
                                "log_fiber_size": entropy,
                            }
                        )
    np.savez_compressed(out / "linear_models.npz", **coefficients)
    tables = pd.DataFrame(rows)
    tables.to_csv(out / "tables.csv", index=False)
    pd.DataFrame(training).to_csv(out / "training.csv", index=False)
    summary = []
    for (null, task, model), block in tables.groupby(["null", "task", "model"], sort=False):
        summary.append(
            {
                "null": null,
                "task": task,
                "model": model,
                "mean_log_e_raw": block["log_e_raw"].mean(),
                "e_mixed": np.exp(mean_exp(block["log_e_mixed"])),
                "p_bonferroni": min(1.0, len(block) * block["p_direction"].min()),
            }
        )
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("whole_tables", type=Path)
    args = parser.parse_args()
    source = args.whole_tables
    cfg = yaml.safe_load(CONFIG.read_text())
    ridge = yaml.safe_load(CONDITIONAL_CONFIG.read_text())["ridge"]
    with recording(
        "fixed-margin-training",
        {
            **cfg,
            "ridge": ridge,
            "input_run": source.name,
            "tile_seed": TILE_SEED,
            "simulation_seed": SIMULATION_SEED,
            "replicates": REPLICATES,
        },
        output_root=OUTPUT,
    ) as out:
        verify(source)
        dump(out / "inputs.json", {source.name: sha256(source / "sha256.json")})
        simulate(np.array(cfg["scales"]), ridge, out)
        real_data(source, cfg, ridge, out)
