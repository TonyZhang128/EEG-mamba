"""Compare fixed optimization steps on the archived EEGMamba validation splits."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from src.common.utils.env import sha256
from src.common.utils.seed import set_seed
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import TrialWindowDataset, classify
from src.tasks.emotion.models.deap_baselines import build_baseline
from src.tasks.emotion.training.deap_loop import fit_candidate, predict
from src.tasks.emotion.training.deap_run import write_csv
from tools.emotion.deap_diagnostic_run import dump, indices, load, recording

SUBJECTS = ("s01", "s02", "s23", "s24")
CHECKPOINT_EPOCHS = (30, 90)


def fit_subject(out, subject, split, cache, labels, config):
    data, training = config["dataset"], config["training"]
    device = torch.device(training["device"])
    seed = config["seed"]
    unit = out / subject
    unit.mkdir()
    train = TrialWindowDataset(cache, labels, indices(split["train"]), data, "raw")
    validation = TrialWindowDataset(cache, labels, indices(split["validation"]), data, "raw")
    if (len(train), len(validation), train.n_windows, training["batch_size"]) != (
        24,
        8,
        1,
        8,
    ):
        raise ValueError("The fixed step comparison requires 24 train and 8 validation trials")
    stats = train.fit()
    train.normalize(stats)
    validation.normalize(stats)
    np.savez(unit / "standardizer.npz", mean=stats[0], std=stats[1])

    set_seed(seed)
    model = build_baseline(
        "eegmamba",
        "raw",
        train.shape,
        data["sfreq"],
        config["channel_names"],
        config["model_params"],
    )
    start = monotonic()
    history = []
    scores = {}

    def observe(row):
        epoch = row["epoch"]
        history.append({**row, "steps": 3 * epoch, "elapsed_seconds": monotonic() - start})
        if epoch <= 2 or epoch % 10 == 0:
            print(
                f"{subject} epoch={epoch} elapsed={history[-1]['elapsed_seconds']:.1f}s",
                flush=True,
            )
        if epoch in config["checkpoint_epochs"]:
            metrics, _, probabilities = predict(model, validation, 8, device)
            steps = 3 * epoch
            scores[steps] = {**metrics, "steps": steps, "epoch": epoch}
            torch.save(
                {key: value.detach().cpu() for key, value in model.state_dict().items()},
                unit / f"model-step-{steps}.pt",
            )
            write_csv(
                unit / f"validation-step-{steps}.csv",
                [
                    {**trial, "prob_high": float(probability)}
                    for trial, probability in zip(split["validation"], probabilities, strict=True)
                ],
            )

    try:
        fit_candidate(model, train, validation, training, device, seed, on_epoch_end=observe)
    finally:
        if history:
            write_csv(unit / "history.csv", history)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    reference = args.reference_run
    archived_cfg = load(reference / "config.json")
    archived_summary = load(reference / "summary.json")
    if (
        archived_summary["status"] != "completed"
        or archived_cfg["model"] != "eegmamba"
        or archived_cfg["protocol"] != "subject-dependent"
        or archived_cfg["task"] != "valence"
        or archived_cfg["seed"] != 42
    ):
        raise ValueError("Expected the completed BP-001 v2.2 EEGMamba seed 42 Valence reference")
    split_path = reference / "splits.json"
    if sha256(split_path) != archived_summary["split_sha256"]:
        raise ValueError("The archived split SHA-256 does not match")
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal GPU is unavailable to the local PyTorch process")

    baseline = archived_cfg["candidates"]["baseline"]
    selected_subjects = SUBJECTS[:1] if args.timing_only else SUBJECTS
    checkpoints = (2,) if args.timing_only else CHECKPOINT_EPOCHS
    training = {**baseline["training"], "device": args.device, "epochs": checkpoints[-1]}
    data = archived_cfg["dataset"]
    cache = load_deap_cache(data["cache_dir"])
    labels = classify(cache, archived_cfg["task"], data["bounds"])
    archived_splits = load(split_path)
    splits = {
        subject: {part: archived_splits[subject][part] for part in ("train", "validation")}
        for subject in selected_subjects
    }
    seed = archived_cfg["seed"]
    params = {
        "protocol": archived_cfg["protocol_version"],
        "task": archived_cfg["task"],
        "seed": seed,
        "subjects": selected_subjects,
        "checkpoint_epochs": checkpoints,
        "training": training,
        "dataset": data,
        "model_params": baseline["params"],
        "channel_names": archived_cfg["channel_names"],
        "reference_run": reference.name,
        "reference_config_sha256": sha256(reference / "config.json"),
        "reference_split_sha256": archived_summary["split_sha256"],
        "weights_sha256": sha256(Path(baseline["params"]["checkpoint"])),
        "timing_only": args.timing_only,
    }
    with recording("eegmamba-step-pilot", params, output_root=Path("runs/exp-034")) as out:
        current_hashes = load(out / "data.json")
        if any(
            current_hashes[key] != archived_summary["data_sha256"][key]
            for key in ("X_eeg.npy", "y.npy")
        ):
            raise ValueError("The DEAP EEG or labels differ from the archived run")
        dump(out / "splits.json", splits)
        torch.set_num_threads(training["threads"])
        summaries = {
            subject: fit_subject(out, subject, split, cache, labels, params)
            for subject, split in splits.items()
        }
        dump(out / "checkpoints.json", summaries)
        if not args.timing_only:
            paired = [
                {
                    "subject": subject,
                    "macro_f1_90": scores[90]["macro_f1"],
                    "macro_f1_270": scores[270]["macro_f1"],
                    "loss_90": scores[90]["window_loss"],
                    "loss_270": scores[270]["window_loss"],
                    "macro_f1_delta": scores[270]["macro_f1"] - scores[90]["macro_f1"],
                    "loss_delta": scores[270]["window_loss"] - scores[90]["window_loss"],
                }
                for subject, scores in summaries.items()
            ]
            write_csv(out / "paired.csv", paired)
            delta = {
                key: float(np.mean([row[key] for row in paired]))
                for key in ("macro_f1_delta", "loss_delta")
            }
            delta["passes_gate"] = delta["macro_f1_delta"] >= 0.03 and delta["loss_delta"] < 0
            dump(out / "summary.json", delta)
            print(delta, flush=True)


if __name__ == "__main__":
    main()
