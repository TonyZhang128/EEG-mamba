"""Local evaluation of the locked DEAP probe on an authorized DREAMER MAT file."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin import mean_exp
from tools.emotion.freeze_deap_transfer_probe import CONFIG, trial_features

OUTPUT = Path("runs/exp-011-external")
RAW_CHANNELS = (
    "AF3",
    "F7",
    "F3",
    "FC5",
    "T7",
    "P7",
    "O1",
    "O2",
    "P8",
    "T8",
    "FC6",
    "F4",
    "F8",
    "AF4",
)
TASKS = ("valence", "arousal")
RATING_FIELDS = ("ScoreValence", "ScoreArousal")
DRAWS = 9999
RANK_SEED = 20261217


def read_signals(path, cfg, *, expected=(23, 18), feature_fn=trial_features):
    archive = loadmat(path, variable_names=["DREAMER"], simplify_cells=True)
    content = archive.get("DREAMER")
    if not isinstance(content, dict):
        raise TypeError("DREAMER is not a readable MATLAB structure")
    if int(content["EEG_SamplingRate"]) != cfg["sfreq"]:
        raise ValueError("DREAMER sample rate differs from the locked probe")
    rows, columns = expected
    subjects = content["Data"]
    if len(subjects) != rows:
        raise ValueError("Unexpected number of participants in DREAMER.Data")
    scores = np.full((rows, columns, len(TASKS)), np.nan)
    width = len(cfg["channels"]) * len(cfg["bands_hz"])
    features = np.full((rows, columns, width), np.nan)
    matching = [RAW_CHANNELS.index(ch) for ch in cfg["channels"]]
    n_short = n_missing = 0
    for i, person in enumerate(subjects):
        eeg = person["EEG"]["stimuli"]
        if len(eeg) != columns:
            raise ValueError(f"Participant {i + 1} has an unexpected stimulus index length")
        for d, name in enumerate(RATING_FIELDS):
            labels = np.asarray(person[name], dtype=float).reshape(-1)
            if labels.size != columns:
                raise ValueError(f"Unexpected {name} shape for participant {i + 1}")
            valid = np.isfinite(labels)
            if not np.isin(labels[valid], np.arange(1, 6)).all():
                raise ValueError(f"{name} does not follow the declared DREAMER 1–5 scale")
            scores[i, :, d] = labels
        for j, item in enumerate(eeg):
            if not np.size(item):
                n_missing += 1
                continue
            waveform = np.asarray(item, dtype=float)
            if waveform.ndim != 2 or waveform.shape[1] != len(RAW_CHANNELS):
                raise ValueError(
                    f"Unexpected waveform dimensions for participant {i + 1}, trial {j + 1}"
                )
            segment = waveform[-cfg["stimulus_seconds"] * cfg["sfreq"] :, matching].T
            if (
                segment.shape[1] < cfg["stimulus_seconds"] * cfg["sfreq"]
                or not np.isfinite(segment).all()
            ):
                n_short += 1
                continue
            features[i, j] = feature_fn(segment, cfg)
    return (
        features,
        scores,
        {
            "rows": rows,
            "columns": columns,
            "missing_eeg": n_missing,
            "short_or_nonfinite_eeg": n_short,
        },
    )


def run_scores(x, probe):
    scale = probe["scale"]
    if np.any(scale <= 0):
        raise ValueError("Frozen scale must be positive")
    z = (x - probe["mean"]) / scale
    return np.stack(
        [
            np.einsum("svd,d->sv", z, probe[f"{task}_coefficients"]) + probe[f"{task}_intercept"]
            for task in TASKS
        ],
        axis=-1,
    )


def evaluate(x, y, cfg, method):
    """Infer from frozen scores; missing observed-mask entries contribute no labels."""
    rng = np.random.default_rng(cfg["split_seed"])
    n, m = y.shape[:2]
    groups = [np.array_split(rng.permutation(k), (k + 7) // 8) for k in (n, m)]
    scales = np.asarray(cfg["scales"])
    details, output = [], []
    rng_null = np.random.default_rng(RANK_SEED)
    for d, task in enumerate(TASKS):
        rows = []
        null_joint = np.zeros(DRAWS)
        stat_joint = 0.0
        tie_tolerance = 0.0
        partition = 0
        for s in groups[0]:
            for v in groups[1]:
                observed_rating = y[s[:, None], v, d]
                score = x[s[:, None], v, d]
                mask = np.isfinite(observed_rating) & np.isfinite(score)
                binary = (observed_rating > cfg["dreamer_threshold"]).astype(int)
                fiber = MarginFiber(binary, mask)
                masked_score = np.where(mask, score, 0)
                gs = log_e(fiber, binary, scales[:, None, None] * masked_score)
                data = fiber.sample(DRAWS, rng_null)
                rank_null = np.einsum("tij,ij->t", data, masked_score)
                stat = np.sum(masked_score * binary)
                eps = 32 * np.finfo(float).eps * np.abs(masked_score).sum()
                p = (1 + (rank_null >= stat - eps).sum()) / (1 + DRAWS)
                rows.append(gs)
                details.append(
                    {
                        "task": task,
                        "block": partition,
                        "subject_indices": s.tolist(),
                        "stimulus_indices": v.tolist(),
                        "cells": int(mask.sum()),
                        "potential_cells": int(mask.size),
                        "log_support": fiber.log_size,
                        "direction_p": p,
                        "log_e_mixture": mean_exp(gs),
                    }
                )
                null_joint += rank_null
                stat_joint += stat
                tie_tolerance += eps
                partition += 1
        block_ratios = np.stack(rows)
        e_average = mean_exp(mean_exp(block_ratios, axis=1))
        result = {"task": task, "blocks": len(rows), "method": method}
        if method == "joint":
            result.update(
                log_e=mean_exp(block_ratios.sum(axis=0)),
                direction_p=(1 + (null_joint >= stat_joint - tie_tolerance).sum()) / (1 + DRAWS),
            )
        else:
            p = min(item["direction_p"] for item in details if item["task"] == task)
            result.update(log_e=e_average, direction_p=min(1, len(rows) * p))
        result["e"] = np.exp(result["log_e"])
        result["crosses_locked_e_threshold"] = result["e"] >= 1 / cfg["alpha_per_task"]
        output.append(result)
    return pd.DataFrame(output), pd.DataFrame(details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authorized_mat", type=Path)
    parser.add_argument("probe_run", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--combine", choices=("mean", "joint"), default="mean")
    args = parser.parse_args()
    verify(args.probe_run)
    config = load(args.probe_run / "config.json")
    if config["protocol_sha256"] != sha256(CONFIG):
        raise ValueError("Frozen probe and study configuration do not match")
    with recording(
        "dreamer-preflight" if args.preflight else "dreamer-locked",
        {
            "combine": args.combine,
            "preflight": args.preflight,
            "deap_probe_sha256": sha256(args.probe_run / "frozen_probe.npz"),
            "dreamer_sha256": sha256(args.authorized_mat),
            "protocol_sha256": config["protocol_sha256"],
        },
        output_root=OUTPUT,
    ) as out:
        x, y, audit = read_signals(args.authorized_mat, config)
        complete_x = np.isfinite(x).all(axis=-1)
        dump(
            out / "input_audit.json",
            {
                **audit,
                "usable_waveforms": int(complete_x.sum()),
                "available_ratings": np.isfinite(y).sum(axis=(0, 1)).tolist(),
            },
        )
        if args.preflight:
            return
        with np.load(args.probe_run / "frozen_probe.npz") as model:
            scores = run_scores(x, model)
        summary, blocks = evaluate(scores, y, config, args.combine)
        summary.to_csv(out / "summary.csv", index=False)
        blocks.to_csv(out / "blocks.csv", index=False)


if __name__ == "__main__":
    main()
