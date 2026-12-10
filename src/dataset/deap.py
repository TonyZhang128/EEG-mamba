"""DEAP EEG 数据加载、预处理与被试内折划分。

缓存由 tools/emotion/prepare_deap.py 生成，形状为：
    X_eeg.npy  (n_subjects, n_trials, n_channels, n_samples) float32
    y.npy      (n_subjects, n_trials, 4) float32
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

TASK_TO_INDEX = {"valence": 0, "arousal": 1}
BASELINE_SAMPLES = 3 * 128
CROP_START = BASELINE_SAMPLES


@dataclass(frozen=True)
class DEAPCache:
    x: np.ndarray  # memmap, (S, Trials, C, T)
    y: np.ndarray  # (S, Trials, 4)
    meta: dict

    @property
    def subject_ids(self) -> list[str]:
        return list(self.meta["subjects"])


@dataclass(frozen=True)
class FoldTensors:
    fold: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    train_index: np.ndarray
    test_index: np.ndarray


def load_deap_cache(cache_dir: str | Path = "data/processed/deap") -> DEAPCache:
    cache_dir = Path(cache_dir)
    x = np.load(cache_dir / "X_eeg.npy", mmap_mode="r")
    y = np.load(cache_dir / "y.npy")
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    if x.shape[:2] != y.shape[:2]:
        raise ValueError(f"X/y subject/trial mismatch: {x.shape} vs {y.shape}")
    return DEAPCache(x=x, y=y, meta=meta)


def binarize_labels(labels: np.ndarray, task: str) -> np.ndarray:
    if task not in TASK_TO_INDEX:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(TASK_TO_INDEX)}")
    return (labels[:, TASK_TO_INDEX[task]] >= 5).astype(np.int64)


def baseline_correct_and_crop(
    x: np.ndarray,
    baseline_samples: int = BASELINE_SAMPLES,
    crop_start: int = CROP_START,
) -> np.ndarray:
    """x: (n_trials, C, T) -> baseline-corrected 60 s segment."""
    baseline_mean = x[..., :baseline_samples].mean(axis=-1, keepdims=True, dtype=np.float64)
    corrected = x.astype(np.float64) - baseline_mean
    return corrected[..., crop_start:].astype(np.float32)


def fit_standardizer(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std fitted on training trials only. train: (n, C, T)."""
    mean = train.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = train.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, 1e-6)


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean[None, :, None]) / std[None, :, None]).astype(np.float32)


def make_folds(
    cache: DEAPCache,
    subject_index: int,
    task: str,
    *,
    n_splits: int = 5,
    split_seed: int = 42,
    baseline_samples: int = BASELINE_SAMPLES,
    crop_start: int = CROP_START,
) -> list[FoldTensors]:
    labels = binarize_labels(cache.y[subject_index], task)
    if np.bincount(labels, minlength=2).min() < n_splits:
        raise ValueError(
            f"subject {cache.subject_ids[subject_index]} has too few samples per class "
            f"for {n_splits}-fold stratified CV: {np.bincount(labels, minlength=2)}"
        )

    x_subject = np.asarray(cache.x[subject_index])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    folds: list[FoldTensors] = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        x_train_raw = baseline_correct_and_crop(x_subject[train_idx], baseline_samples, crop_start)
        x_test_raw = baseline_correct_and_crop(x_subject[test_idx], baseline_samples, crop_start)
        mean, std = fit_standardizer(x_train_raw)
        x_train = apply_standardizer(x_train_raw, mean, std)
        x_test = apply_standardizer(x_test_raw, mean, std)

        folds.append(
            FoldTensors(
                fold=fold,
                x_train=torch.from_numpy(x_train),
                y_train=torch.from_numpy(labels[train_idx]),
                x_test=torch.from_numpy(x_test),
                y_test=torch.from_numpy(labels[test_idx]),
                train_index=train_idx,
                test_index=test_idx,
            )
        )
    return folds
