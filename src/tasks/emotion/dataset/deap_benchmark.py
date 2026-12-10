"""DEAP BP-001 v2.0 trial/subject splitting and split-local preprocessing."""

from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, DEAPCache
from src.tasks.emotion.dataset.deap_features import extract_features, windows

PARTITIONS = ("train", "validation", "test")
INPUTS = ("raw", "de", "de_lds", "psd", "psd_lds")
Trial = tuple[int, int]


def classify(cache: DEAPCache, task: str, bounds: list[float]) -> np.ndarray:
    """Match LibEER's inclusive low-first branch and discard the gap (-1)."""
    low, high = bounds
    if not 1 <= low <= high <= 9:
        raise ValueError("Expected 1 <= low <= high <= 9")
    values = cache.y[..., TASK_TO_INDEX[task]]
    if not np.isfinite(values).all() or np.any((values < 1) | (values > 9)):
        raise ValueError(f"Invalid DEAP {task} ratings")
    return np.where(values <= low, 0, np.where(values >= high, 1, -1))


def make_splits(
    labels: np.ndarray, protocol: str, seed: int, *, smoke: bool = False
) -> Iterator[tuple[int | None, dict[str, list[Trial]]]]:
    """Adapt LibEER's 60:20:20 setting, split.py, commit dddff977 (MIT)."""
    rng = random.Random(seed)
    n_subjects, _ = labels.shape
    if protocol == "subject-independent":
        subjects = list(range(n_subjects))
        rng.shuffle(subjects)
        held_out = n_subjects // 5
        if not held_out:
            raise ValueError("Subject-independent evaluation requires at least five subjects")
        groups = (subjects[2 * held_out :], subjects[held_out : 2 * held_out], subjects[:held_out])
        if smoke:
            groups = (groups[0][:2], groups[1][:1], groups[2][:1])
        yield (
            None,
            {
                name: [(s, int(t)) for s in group for t in np.flatnonzero(labels[s] >= 0)]
                for name, group in zip(PARTITIONS, groups)
            },
        )
    elif protocol == "subject-dependent":
        for subject in range(1 if smoke else n_subjects):
            split = {name: [] for name in PARTITIONS}
            others = []
            classes = {}
            for trial, label in enumerate(labels[subject]):
                if label >= 0:
                    classes.setdefault(label, []).append(trial)
            for trials in classes.values():
                rng.shuffle(trials)
                held_out = len(trials) // 5
                trained = 3 * len(trials) // 5
                split["test"].extend(trials[:held_out])
                split["validation"].extend(trials[held_out : 2 * held_out])
                split["train"].extend(trials[2 * held_out : 2 * held_out + trained])
                others.extend(trials[2 * held_out + trained :])
            rng.shuffle(others)
            target = sum(map(len, classes.values())) // 5
            test = target - len(split["test"])
            validation = target - len(split["validation"])
            split["test"].extend(others[:test])
            split["validation"].extend(others[test : test + validation])
            split["train"].extend(others[test + validation :])
            yield subject, {name: [(subject, t) for t in trials] for name, trials in split.items()}
    else:
        raise ValueError(f"Unknown protocol: {protocol}")


def correct_trial(trial: np.ndarray, sfreq: int, mode: str) -> np.ndarray:
    """Discard 3 s baseline; optionally subtract its phase mean or DC mean."""
    base = trial[:, : 3 * sfreq].reshape(len(trial), 3, sfreq)
    stimulus = trial[:, 3 * sfreq :]
    if mode == "none":
        return np.array(stimulus, copy=True)
    if mode == "dc_mean":
        return stimulus - base.mean(axis=(1, 2))[:, None]
    if mode != "libeer":
        raise ValueError(f"Unknown baseline correction: {mode}")
    corrected = stimulus.reshape(len(trial), -1, sfreq) - base.mean(axis=1)[:, None, :]
    return corrected.reshape(stimulus.shape)


class TrialWindowDataset(Dataset):
    """Views of raw trial windows or arrays of band features, normalized on access."""

    def __init__(
        self, cache: DEAPCache, labels: np.ndarray, trials: list[Trial], cfg: dict, kind: str
    ) -> None:
        if not trials:
            raise ValueError("Empty DEAP partition")
        sfreq = cfg["sfreq"]
        length = round(cfg["window_seconds"] * sfreq)
        stride = round(cfg["stride_seconds"] * sfreq)
        self.trials = trials
        self.labels = np.array([labels[s, t] for s, t in trials])
        self.raw = kind == "raw"
        self.arrays = []
        for subject, trial in trials:
            waveform = correct_trial(cache.x[subject, trial], sfreq, cfg["baseline"])
            if self.raw:
                samples = windows(waveform, length, stride)
            else:
                samples = extract_features(waveform, kind, sfreq, cfg["bands_hz"], length, stride)
            if cfg.get("max_windows_per_trial"):
                samples = samples[: cfg["max_windows_per_trial"]]
            self.arrays.append(samples)
        self.n_windows = len(self.arrays[0])
        self.shape = self.arrays[0].shape[1:]

    def fit(self) -> tuple[np.ndarray, np.ndarray]:
        """The runner calls this on training data. Float64 moments avoid cancellation."""
        axes = (0, 2) if self.raw else (0,)
        size = (len(self.arrays) * self.n_windows) * (self.shape[-1] if self.raw else 1)
        mean = sum(x.sum(axis=axes, dtype=np.float64) for x in self.arrays) / size
        square_mean = sum(np.square(x, dtype=np.float64).sum(axis=axes) for x in self.arrays) / size
        std = np.maximum(np.sqrt(np.maximum(square_mean - mean**2, 0)), 1e-6)
        if self.raw:
            mean, std = mean[:, None], std[:, None]
        return mean.astype(np.float32), std.astype(np.float32)

    def __len__(self) -> int:
        return len(self.trials) * self.n_windows

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int, int]:
        trial, window = divmod(index, self.n_windows)
        x = (self.arrays[trial][window] - self.mean) / self.std
        return torch.from_numpy(x), int(self.labels[trial]), trial, window

    @property
    def tensor_bytes(self) -> int:
        dtype = np.result_type(self.arrays[0], self.mean, self.std)
        return len(self) * (np.prod(self.shape).item() * dtype.itemsize + 8)

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize normalized windows in trial order and their `int64` labels."""
        dtype = np.result_type(self.arrays[0], self.mean, self.std)
        x = np.concatenate(self.arrays, axis=0, dtype=dtype)
        np.subtract(x, self.mean, out=x)
        np.divide(x, self.std, out=x)
        y = np.repeat(self.labels.astype(np.int64, copy=False), self.n_windows)
        return torch.from_numpy(x), torch.from_numpy(y)

    def normalize(self, stats: tuple[np.ndarray, np.ndarray]) -> None:
        self.mean, self.std = stats
