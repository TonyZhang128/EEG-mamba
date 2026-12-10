"""将 DEAP 预处理版 .mat 转换为 float32 numpy 缓存。

用法：
    uv run --locked python -m tools.emotion.prepare_deap \
        --raw-dir data/deapdata --out-dir data/processed/deap

输出：
    X_eeg.npy  (n_subjects, n_trials, 32, 8064) float32
    y.npy      (n_subjects, n_trials, 4) float32
    meta.json, source_sha256.json

缓存保留完整 63 秒（前 3 秒为基线），基线校正与裁剪由数据管线负责。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio

SUBJECT_IDS = [f"s{i:02d}" for i in range(1, 33)]

# DEAP 文档中的 32 导 EEG 顺序（前 32 通道）
EEG_CHANNELS = [
    "Fp1",
    "AF3",
    "F3",
    "F7",
    "FC5",
    "FC1",
    "C3",
    "T7",
    "CP5",
    "CP1",
    "P3",
    "P7",
    "PO3",
    "O1",
    "Oz",
    "Pz",
    "Fp2",
    "AF4",
    "Fz",
    "F4",
    "F8",
    "FC6",
    "FC2",
    "Cz",
    "C4",
    "T8",
    "CP6",
    "CP2",
    "P4",
    "P8",
    "PO4",
    "O2",
]
PERIPHERAL_CHANNELS = [
    "hEOG",
    "vEOG",
    "zEMG",
    "tEMG",
    "GSR",
    "Respiration",
    "Plethysmograph",
    "Temperature",
]
LABEL_NAMES = ["valence", "arousal", "dominance", "liking"]

N_EEG = len(EEG_CHANNELS)
N_TRIALS = 40
N_SAMPLES = 8064
SAMPLE_RATE = 128
BASELINE_SAMPLES = 3 * SAMPLE_RATE


def _load_subject(path: Path) -> tuple[np.ndarray, np.ndarray]:
    mat = sio.loadmat(path)
    data = np.asarray(mat["data"], dtype=np.float32)
    labels = np.asarray(mat["labels"], dtype=np.float32)
    expected_x = (N_TRIALS, N_EEG + len(PERIPHERAL_CHANNELS), N_SAMPLES)
    expected_y = (N_TRIALS, len(LABEL_NAMES))
    if data.shape != expected_x:
        raise ValueError(f"{path}: data shape {data.shape} != {expected_x}")
    if labels.shape != expected_y:
        raise ValueError(f"{path}: labels shape {labels.shape} != {expected_y}")
    if not np.isfinite(data).all() or not np.isfinite(labels).all():
        raise ValueError(f"{path}: contains NaN or Inf")
    return data[:, :N_EEG, :], labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/deapdata"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/deap"))
    args = parser.parse_args()

    if args.out_dir.exists() or args.out_dir.is_symlink():
        parser.error(f"Output directory already exists: {args.out_dir}")
    if args.out_dir.parent.resolve().is_relative_to(Path("data").resolve()):
        parser.error("Use an external cache path or configure data/processed as a symlink")
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)

    shape = (len(SUBJECT_IDS), N_TRIALS, N_EEG, N_SAMPLES)
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent, prefix=".prepare_deap_") as tmp:
        staging = Path(tmp) / "cache"
        staging.mkdir()
        x = np.lib.format.open_memmap(
            staging / "X_eeg.npy", mode="w+", dtype=np.float32, shape=shape
        )
        y = np.empty((len(SUBJECT_IDS), N_TRIALS, len(LABEL_NAMES)), dtype=np.float32)
        source_hashes = {}
        for index, subject in enumerate(SUBJECT_IDS):
            path = args.raw_dir / f"{subject}.mat"
            x[index], y[index] = _load_subject(path)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024**2), b""):
                    digest.update(block)
            source_hashes[path.name] = digest.hexdigest()
            print(f"{subject}: X={shape[1:]} y={y[index].shape}")
        x.flush()
        del x
        np.save(staging / "y.npy", y)
        meta = {
            "dataset": "DEAP (preprocessed)",
            "subjects": SUBJECT_IDS,
            "n_subjects": len(SUBJECT_IDS),
            "n_trials_per_subject": N_TRIALS,
            "n_channels": N_EEG,
            "channels": EEG_CHANNELS,
            "excluded_peripheral_channels": PERIPHERAL_CHANNELS,
            "labels": LABEL_NAMES,
            "sample_rate": SAMPLE_RATE,
            "n_samples": N_SAMPLES,
            "baseline_samples": BASELINE_SAMPLES,
            "source_dir": str(args.raw_dir.resolve()),
            "shapes": {"X_eeg": list(shape), "y": list(y.shape)},
        }
        for name, value in (("meta.json", meta), ("source_sha256.json", source_hashes)):
            (staging / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.out_dir)
    print(f"Saved cache to {args.out_dir}")


if __name__ == "__main__":
    main()
