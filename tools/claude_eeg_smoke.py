"""Verify MNE and Braindecode on six public PhysioNet EEGMMIDB recordings."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import mne
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.common.utils.env import collect_env, sha256, snapshot_source
from src.common.utils.seed import set_seed
from src.tasks.emotion.evaluation.deap_metrics import binary_metrics
from src.tasks.emotion.models.deap_baselines import build_baseline

DATASET_URL = "https://physionet.org/files/eegmmidb/1.0.0"
SUBJECTS = {"train": ("S001", "S002"), "test": ("S003",)}
RECORDINGS = (4, 8)
EVENTS = {"T1": 1, "T2": 2}
LABELS = ("Left fist imagery", "Right fist imagery")
PACKAGES = ("mne", "braindecode", "torch", "mne-icalabel", "autoreject", "meegkit", "pyriemann")
CONFIG = {
    "device": "cpu",
    "seed": 42,
    "sfreq": 160,
    "channels": 64,
    "bandpass_hz": [1, 40],
    "window_seconds": [0.5, 2.5],
    "epochs": 3,
    "batch_size": 8,
    "learning_rate": 0.001,
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("claude-eeg-smoke-%Y%m%dT%H%M%S%fZ")
    output = args.output_root / run_id
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run: {output.resolve()}", flush=True)

    plt.switch_backend("Agg")
    torch.set_num_threads(2)
    set_seed(CONFIG["seed"])
    write_json(output / "config.json", {**CONFIG, "subjects": SUBJECTS, "recordings": RECORDINGS})
    write_json(
        output / "env.json", {**collect_env(), "packages": {p: version(p) for p in PACKAGES}}
    )
    snapshot_source(output / "source.tar.gz")

    manifest = args.data_dir / "SHA256SUMS.txt"
    checksums = {
        name: digest
        for digest, name in (line.split() for line in manifest.read_text().splitlines())
    }
    sources, rows, data, labels = [], [], {}, {}
    sfreq = CONFIG["sfreq"]
    start, stop = CONFIG["window_seconds"]
    channel_names = None
    for split, subjects in SUBJECTS.items():
        split_data = []
        for subject in subjects:
            for recording in RECORDINGS:
                name = f"{subject}R{recording:02d}.edf"
                relative = f"{subject}/{name}"
                path = args.data_dir / name
                digest = sha256(path)
                if digest != checksums[relative]:
                    raise ValueError(f"PhysioNet SHA-256 mismatch: {relative}")
                raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR").pick("eeg")
                mne.datasets.eegbci.standardize(raw)
                if channel_names is None:
                    channel_names = raw.ch_names
                if raw.info["sfreq"] != sfreq or raw.ch_names != channel_names:
                    raise ValueError(f"Unexpected sampling rate or channel order in {name}")
                if len(channel_names) != CONFIG["channels"]:
                    raise ValueError(f"Unexpected channel count in {name}")
                events, _ = mne.events_from_annotations(raw, event_id=EVENTS, verbose="ERROR")
                raw.filter(*CONFIG["bandpass_hz"], verbose="ERROR")
                raw.set_eeg_reference("average", verbose="ERROR")
                trials = mne.Epochs(
                    raw,
                    events,
                    EVENTS,
                    tmin=start,
                    tmax=stop - 1 / sfreq,
                    baseline=None,
                    preload=True,
                    verbose="ERROR",
                )
                split_data.append(trials.get_data())
                sources.append(
                    {
                        "url": f"{DATASET_URL}/{relative}",
                        "sha256": digest,
                        "cue_events": len(events),
                        "retained_epochs": len(trials),
                        "raw_samples": int(raw.n_times),
                    }
                )
                rows.extend(
                    {
                        "split": split,
                        "subject": subject,
                        "recording": name,
                        "cue_sample": int(sample),
                        "label": int(event - 1),
                    }
                    for sample, _, event in trials.events
                )
                print(f"{name} {split}: retained {len(trials)}/{len(events)} cues", flush=True)
        data[split] = np.concatenate(split_data)
        labels[split] = np.array([row["label"] for row in rows if row["split"] == split])
    write_json(
        output / "dataset.json",
        {"version": "1.0.0", "checksum_list_sha256": sha256(manifest), "files": sources},
    )
    write_json(output / "splits.json", rows)
    for split, samples in data.items():
        if samples.shape[1:] != (CONFIG["channels"], round((stop - start) * sfreq)):
            raise ValueError(f"Unexpected epoch dimensions: {split} {samples.shape}")
        if not np.isfinite(samples).all() or set(labels[split]) != {0, 1}:
            raise ValueError(f"Non-finite EEG or missing class in {split}")

    # Compute spectral summaries in physical units before training-set normalization.
    motor_channels = [channel_names.index(ch) for ch in ("C3", "C4")]
    psd, freqs = mne.time_frequency.psd_array_welch(
        data["test"][:, motor_channels],
        sfreq,
        fmin=1,
        fmax=40,
        n_fft=data["test"].shape[-1],
        window="hamming",
        verbose="ERROR",
    )
    if not np.isfinite(psd).all():
        raise ValueError("Non-finite PSD")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for label, name in enumerate(LABELS):
        mean_psd = psd[labels["test"] == label].mean(axis=(0, 1))
        ax.semilogy(freqs, mean_psd * 1e12, label=name)
    ax.set(xlabel="Frequency (Hz)", ylabel="PSD (µV²/Hz)", title="S003 · Mean EEG PSD at C3 and C4")
    ax.legend()
    fig.savefig(output / "psd.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(
        output / "psd.npz", frequencies_hz=freqs, psd_v2_hz=psd, labels=labels["test"]
    )

    mean = data["train"].mean(axis=(0, 2), keepdims=True)
    scale = data["train"].std(axis=(0, 2), keepdims=True).clip(min=1e-12)
    x = {
        split: torch.from_numpy(((values - mean) / scale).astype(np.float32))
        for split, values in data.items()
    }
    train_set = TensorDataset(x["train"], torch.from_numpy(labels["train"]).long())
    batches = DataLoader(train_set, batch_size=CONFIG["batch_size"], shuffle=True)
    model = build_baseline("eegnet", "raw", tuple(x["train"].shape[1:]), sfreq, channel_names, {})
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(CONFIG["epochs"]):
        total_loss = 0.0
        for samples, target in batches:
            optimizer.zero_grad()
            loss = criterion(model(samples), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(target)
        losses.append(total_loss / len(train_set))
        print(f"Epoch {epoch + 1}: loss={losses[-1]:.6f}", flush=True)

    model.eval()
    with torch.inference_mode():
        logits = model(x["test"])
        if logits.shape != (len(labels["test"]), 2) or not torch.isfinite(logits).all():
            raise ValueError("EEGNet did not produce finite two-class scores for all test epochs")
        probabilities = logits.softmax(dim=1)[:, 1].numpy()
    metrics = {
        "run_id": run_id,
        "epoch_shapes": {split: list(tensor.shape) for split, tensor in x.items()},
        "train_loss": losses,
        **binary_metrics(labels["test"], probabilities),
    }
    test_rows = [row for row in rows if row["split"] == "test"]
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*test_rows[0], "prob_right"])
        writer.writeheader()
        writer.writerows(
            {**row, "prob_right": float(p)} for row, p in zip(test_rows, probabilities)
        )
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
