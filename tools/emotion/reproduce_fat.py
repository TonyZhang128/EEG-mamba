"""Reproduce FAT on DEAP and separate its protocol choices from model quality.

The released FAT code (YanhaoHuang23/FAT) reports 90.10% subject-dependent
Valence accuracy. Its DEAP path differs from a trial-level benchmark in four
ways that this tool can toggle independently:

* ``repo6_4``: 3 train + 2 test trials per class (10 of 40 trials used) instead
  of the paper's stated 10-fold scheme.
* ``paper10fold``: per-subject 10-fold over the usable trials.
* ``pooled10fold``: the paper's "all subjects in train and test" reading, where
  one model is trained on pooled trials from every subject.
* ``test``: the best epoch is selected on the test set every epoch.
* ``combined``: per-channel standardization uses train + test windows.
* window-level accuracy instead of trial-level decisions.

Every run writes a self-contained artifact directory. Use ``--smoke`` for a
small protocol check; use ``--subjects`` to bound the compute.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.common.models.fat import FAT
from src.common.utils.device import resolve_device
from src.common.utils.env import collect_env, sha256, snapshot_source
from src.common.utils.seed import set_seed
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import classify
from src.tasks.emotion.dataset.fat_features import build_cache, load_cache
from src.tasks.emotion.evaluation.deap_metrics import binary_metrics

logger = logging.getLogger(__name__)
PROTOCOLS = ("repo6_4", "paper10fold", "pooled10fold", "bp")
NORMALIZATIONS = (
    "combined",
    "train",
    "subject_combined",
    "subject_train",
    "global_combined",
    "global_train",
)
SELECTIONS = ("test", "last", "val")


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_manifest(out: Path) -> None:
    manifest = {
        str(path.relative_to(out)): sha256(path)
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "sha256.json"
    }
    write_json(out / "sha256.json", manifest)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scale_frequency_bands(features: np.ndarray) -> np.ndarray:
    scale = np.random.uniform(0.9, 1.1, size=features.shape[-1])
    return features * scale


def add_periodic_perturbation(features: np.ndarray) -> np.ndarray:
    grid = np.linspace(0, 2 * np.pi, features.shape[-1])
    return features + 0.05 * np.sin(2 * grid)


class FatWindowDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,  # (trials, windows, channels, bands)
        labels: np.ndarray,  # (trials,)
        *,
        augment: bool,
    ) -> None:
        self.n_windows = features.shape[1]
        self.x = features.reshape(-1, *features.shape[2:]).astype(np.float32, copy=False)
        self.y = np.repeat(labels, self.n_windows).astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.x[index]
        if self.augment:
            sample = add_periodic_perturbation(scale_frequency_bands(sample))
        return torch.from_numpy(np.ascontiguousarray(sample, dtype=np.float32)), int(self.y[index])


def stack_trials(features: np.ndarray, trials: list[int]) -> np.ndarray:
    return np.stack([np.asarray(features[trial]) for trial in trials])


def standardize(
    train: np.ndarray, test: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """FAT's released code averages over windows and bands, leaving one value per channel."""
    combined = np.concatenate([train, test]) if mode == "combined" else train
    # (trials, windows, channels, bands) -> (channels, samples, bands)
    source = combined.transpose(2, 0, 1, 3).reshape(combined.shape[2], -1, combined.shape[3])
    mean = source.mean(axis=(1, 2)).reshape(1, 1, -1, 1)
    std = np.maximum(source.std(axis=(1, 2)).reshape(1, 1, -1, 1), 1e-8)
    return ((train - mean) / std).astype(np.float32), ((test - mean) / std).astype(np.float32)


def evaluate(
    model: nn.Module,
    dataset: FatWindowDataset,
    device: torch.device,
    batch_size: int,
) -> dict:
    model.eval()
    probabilities, targets = [], []
    loss = 0.0
    with torch.inference_mode():
        loader = DataLoader(dataset, batch_size=batch_size)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
            probabilities.append(logits.softmax(dim=1)[:, 1].cpu())
            targets.append(y.cpu())
    probability = torch.cat(probabilities).numpy()
    target = torch.cat(targets).numpy()
    trial_probability = probability.reshape(-1, dataset.n_windows).mean(axis=1)
    trial_target = target.reshape(-1, dataset.n_windows)[:, 0]
    metrics = binary_metrics(trial_target, trial_probability)
    return {
        "window_accuracy": float((target == (probability >= 0.5)).mean()),
        "window_loss": loss / len(target),
        "trial_accuracy": metrics["accuracy"],
        "trial_macro_f1": metrics["macro_f1"],
        "trial_roc_auc": metrics["roc_auc"],
        "trial_probability": trial_probability,
        "trial_target": trial_target,
        "window_probability": probability,
        "window_target": target,
    }


def train_fold(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    *,
    selection: str,
    val_trials: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    augment: bool,
    mixup: bool,
    device: torch.device,
    seed: int,
    n_chans: int,
    n_bands: int,
    stop_patience: int,
) -> tuple[dict, list[dict], dict]:
    set_seed(seed)
    torch.set_num_threads(1)
    if selection == "val":
        rng = np.random.RandomState(seed)
        held = np.zeros(len(train_labels), dtype=bool)
        per_class = max(1, min(val_trials // len(np.unique(train_labels)), len(train_labels) // 4))
        for label in np.unique(train_labels):
            indices = np.flatnonzero(train_labels == label)
            rng.shuffle(indices)
            held[indices[:per_class]] = True
        if held.all() or not held.any():
            raise ValueError("Validation holdout leaves no training or validation trials")
        fit_features, val_features = train_features[~held], train_features[held]
        fit_labels, val_labels = train_labels[~held], train_labels[held]
    else:
        fit_features, fit_labels = train_features, train_labels
        val_features = val_labels = None

    train_set = FatWindowDataset(fit_features, fit_labels, augment=augment)
    test_set = FatWindowDataset(test_features, test_labels, augment=False)
    val_set = (
        FatWindowDataset(val_features, val_labels, augment=False)
        if val_features is not None
        else None
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = FAT(n_chans=n_chans, n_features=n_bands, n_outputs=2).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_score = -float("inf")
    best_epoch = 0
    stale = 0
    history = []
    final = None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if mixup:
                lam = float(np.random.beta(0.2, 0.2))
                index = torch.randperm(len(x), device=device)
                mixed = lam * x + (1 - lam) * x[index]
                logits = model(mixed)
                loss = lam * nn.functional.cross_entropy(logits, y) + (
                    1 - lam
                ) * nn.functional.cross_entropy(logits, y[index])
            else:
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if selection in ("test", "val"):
            probe = test_set if selection == "test" else val_set
            probe_metrics = evaluate(model, probe, device, batch_size)
            score = probe_metrics["window_accuracy"]
            row.update(
                {
                    "probe_window_accuracy": score,
                    "probe_window_loss": probe_metrics["window_loss"],
                    "probe_trial_macro_f1": probe_metrics["trial_macro_f1"],
                }
            )
            if score > best_score:
                best_score = score
                best_epoch = epoch
                stale = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            else:
                stale += 1
        else:
            stale += 1
        history.append(row)
        if stop_patience and stale >= stop_patience:
            break
        if epoch == epochs:
            final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if selection == "last":
        best_state = final if final is not None else model.state_dict()
        best_epoch = len(history)
    model.load_state_dict(best_state)
    metrics = evaluate(model, test_set, device, batch_size)
    metrics.update(
        {
            "selected_epoch": best_epoch,
            "epochs_run": len(history),
            "probe_best_window_accuracy": None if best_score == -float("inf") else best_score,
        }
    )
    return metrics, history, {"model_state": best_state, "n_parameters": sum(
        p.numel() for p in model.parameters()
    )}


def split_subject(
    labels: np.ndarray,
    protocol: str,
    seed: int,
    *,
    folds: int,
) -> list[tuple[list[int], list[int], list[int] | None]]:
    """Return (train, test, validation) trial indices for one subject/task."""
    usable = np.flatnonzero(labels >= 0)
    if protocol == "repo6_4":
        rng = np.random.RandomState(seed)
        train, test = [], []
        for label in (0, 1):
            indices = usable[labels[usable] == label].copy()
            rng.shuffle(indices)
            if len(indices) < 5:
                raise ValueError("repo6_4 requires at least five usable trials per class")
            train.extend(indices[:3].tolist())
            test.extend(indices[3:5].tolist())
        return [(sorted(train), sorted(test), None)]
    if protocol == "paper10fold":
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        result = []
        for train, test in splitter.split(np.zeros(len(usable)), labels[usable]):
            result.append((usable[train].tolist(), usable[test].tolist(), None))
        return result
    raise ValueError(f"Unknown split protocol: {protocol}")


def pooled_folds(labels_all: np.ndarray, folds: int, seed: int):
    """Stratified trial-level folds pooled over every subject (paper's scheme)."""
    subjects, trials = np.nonzero(labels_all >= 0)
    labels = labels_all[subjects, trials]
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train, test in splitter.split(np.zeros(len(labels)), labels):
        train_pairs = [(int(s), int(t)) for s, t in zip(subjects[train], trials[train])]
        test_pairs = [(int(s), int(t)) for s, t in zip(subjects[test], trials[test])]
        yield train_pairs, test_pairs


def stack_pairs(features: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    if not pairs:
        return np.empty((0, features.shape[2], features.shape[3], features.shape[4]), np.float32)
    return np.stack([np.asarray(features[subject, trial]) for subject, trial in pairs])


def normalize_pooled(
    features: np.ndarray,
    labels_all: np.ndarray,
    train_pairs: list[tuple[int, int]],
    test_pairs: list[tuple[int, int]],
    mode: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Normalize pooled arrays and return the pair order used by the arrays."""
    if mode.startswith("global_"):
        train = stack_pairs(features, train_pairs)
        test = stack_pairs(features, test_pairs)
        train, test = standardize(train, test, "combined" if mode.endswith("combined") else "train")
        return (
            train,
            test,
            np.array([labels_all[s, t] for s, t in train_pairs]),
            np.array([labels_all[s, t] for s, t in test_pairs]),
            train_pairs,
            test_pairs,
        )
    if not mode.startswith("subject_"):
        raise ValueError("Pooled splits require subject_* or global_* normalization")
    from collections import defaultdict

    splits = defaultdict(lambda: {"train": [], "test": []})
    for subject, trial in train_pairs:
        splits[subject]["train"].append(trial)
    for subject, trial in test_pairs:
        splits[subject]["test"].append(trial)
    train_arrays, test_arrays = [], []
    train_labels, test_labels = [], []
    train_order, test_order = [], []
    for subject in sorted(splits):
        subject_train = [(subject, t) for t in splits[subject]["train"]]
        subject_test = [(subject, t) for t in splits[subject]["test"]]
        train = stack_pairs(features, subject_train)
        test = stack_pairs(features, subject_test)
        train, test = standardize(
            train, test, "combined" if mode == "subject_combined" else "train"
        )
        train_arrays.append(train)
        train_order.extend(subject_train)
        train_labels.extend(labels_all[s, t] for s, t in subject_train)
        if subject_test:
            test_arrays.append(test)
            test_order.extend(subject_test)
            test_labels.extend(labels_all[s, t] for s, t in subject_test)
    return (
        np.concatenate(train_arrays),
        np.concatenate(test_arrays),
        np.array(train_labels),
        np.array(test_labels),
        train_order,
        test_order,
    )


def run_pooled(
    args: argparse.Namespace,
    cache,
    features: np.ndarray,
    labels_all: np.ndarray,
    device: torch.device,
    out: Path,
    epochs: int,
    folds: int,
) -> dict:
    fold_rows, history_rows, prediction_rows = [], [], []
    subject_predictions: dict[str, list[tuple[int, float]]] = {}
    subject_folds: dict[str, int] = {}
    split_manifest = {}
    start = time.monotonic()
    for fold, (train_pairs, test_pairs) in enumerate(pooled_folds(labels_all, folds, args.seed)):
        if args.limit_folds and fold >= args.limit_folds:
            break
        split_manifest[str(fold)] = {
            "train": [{"subject": cache.subject_ids[s], "trial_index": t} for s, t in train_pairs],
            "test": [{"subject": cache.subject_ids[s], "trial_index": t} for s, t in test_pairs],
        }
        (
            train_features,
            test_features,
            train_labels,
            test_labels,
            train_pairs,
            test_pairs,
        ) = normalize_pooled(features, labels_all, train_pairs, test_pairs, args.normalize)
        metrics, history, extra = train_fold(
            train_features,
            train_labels,
            test_features,
            test_labels,
            selection="last" if args.selection == "test" and args.smoke else args.selection,
            val_trials=args.val_trials,
            epochs=epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            augment=args.augment,
            mixup=args.mixup,
            device=device,
            seed=args.seed + fold,
            n_chans=features.shape[3],
            n_bands=features.shape[4],
            stop_patience=args.stop_patience,
        )
        fold_rows.append(
            {
                "fold": fold,
                "train_trials": len(train_pairs),
                "test_trials": len(test_pairs),
                "train_windows": len(train_pairs) * features.shape[2],
                "test_windows": len(test_pairs) * features.shape[2],
                **{
                    k: v
                    for k, v in metrics.items()
                    if not k.endswith("probability") and not k.endswith("target")
                },
                "n_parameters": extra["n_parameters"],
            }
        )
        history_rows.extend({"fold": fold, **record} for record in history)
        for (subject, trial), probability, target in zip(
            test_pairs, metrics["trial_probability"], metrics["trial_target"]
        ):
            name = cache.subject_ids[subject]
            prediction_rows.append(
                {
                    "fold": fold,
                    "subject": name,
                    "trial_index": trial,
                    "label": int(target),
                    "prob_high": float(probability),
                    "prediction": int(probability >= 0.5),
                }
            )
            subject_predictions.setdefault(name, []).append((int(target), float(probability)))
            subject_folds[name] = subject_folds.get(name, 0) + 1
        logger.info(
            "%s fold %d | window_acc=%.4f trial_acc=%.4f F1=%.4f epoch=%d",
            out.name,
            fold,
            metrics["window_accuracy"],
            metrics["trial_accuracy"],
            metrics["trial_macro_f1"],
            metrics["selected_epoch"],
        )
        write_json(out / "splits.json", split_manifest)
        write_csv(out / "per_fold.csv", fold_rows)
        write_csv(out / "history.csv", history_rows)
        write_csv(out / "trial_predictions.csv", prediction_rows)
    subject_rows = []
    for name, rows in sorted(subject_predictions.items()):
        metrics = binary_metrics(
            np.array([row[0] for row in rows]), np.array([row[1] for row in rows])
        )
        subject_rows.append(
            {
                "subject": name,
                "folds": subject_folds[name],
                "trial_accuracy": metrics["accuracy"],
                "trial_macro_f1": metrics["macro_f1"],
            }
        )
    write_json(out / "splits.json", split_manifest)
    write_csv(out / "per_fold.csv", fold_rows)
    write_csv(out / "per_subject.csv", subject_rows)
    write_csv(out / "history.csv", history_rows)
    write_csv(out / "trial_predictions.csv", prediction_rows)

    def summarize(name: str, rows: list[dict]) -> dict:
        values = [row[name] for row in rows]
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "n": len(values),
        }

    return {
        "run_id": out.name,
        "status": "completed",
        "protocol": args.protocol,
        "task": args.task,
        "normalize": args.normalize,
        "selection": args.selection,
        "epochs": epochs,
        "folds": folds,
        "window_accuracy": summarize("window_accuracy", fold_rows),
        "trial_accuracy": summarize("trial_accuracy", fold_rows),
        "trial_macro_f1": summarize("trial_macro_f1", fold_rows),
        "per_subject": {
            "trial_accuracy": summarize("trial_accuracy", subject_rows),
            "trial_macro_f1": summarize("trial_macro_f1", subject_rows),
        },
        "elapsed_sec": time.monotonic() - start,
    }


def run(args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    cache = load_deap_cache(args.cache)
    feature_path = Path(args.features)
    if not feature_path.exists():
        logger.info("FAT features missing; building %s", feature_path)
        build_cache(cache, feature_path.parent)
    features = load_cache(feature_path)
    labels_all = classify(cache, args.task, [5, 5])

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    mode = "smoke" if args.smoke else args.tag
    run_id = (
        f"{stamp}_fat-repro_{args.protocol}_{args.task}_norm-{args.normalize}"
        f"_sel-{args.selection}_s{args.seed}_{mode}_{uuid.uuid4().hex[:8]}"
    )
    out = Path(args.output_root) / run_id
    out.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(out / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        subjects = args.subjects or list(range(features.shape[0]))
        folds = 2 if args.smoke else args.folds
        epochs = args.smoke_epochs if args.smoke else args.epochs
        config = {
            "run_id": run_id,
            "protocol": args.protocol,
            "task": args.task,
            "normalize": args.normalize,
            "selection": args.selection,
            "subjects": subjects,
            "folds": folds,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "augment": args.augment,
            "mixup": args.mixup,
            "seed": args.seed,
            "device": str(device),
            "stop_patience": args.stop_patience,
            "features": str(feature_path),
            "feature_meta": json.loads((feature_path.parent / "meta.json").read_text()),
        }
        write_json(out / "config.json", config)
        write_json(out / "env.json", {**collect_env(), "argv": sys.argv})
        write_json(
            out / "data.json",
            {
                "cache_sha256": {
                    name: sha256(Path(args.cache) / name)
                    for name in ("X_eeg.npy", "y.npy", "meta.json")
                },
                "features_sha256": sha256(feature_path),
                "label_rule": "<=5 Low, >5 High (BP-001 v2.0)",
            },
        )
        snapshot_source(out / "source.tar.gz")

        if args.protocol == "pooled10fold":
            pooled_labels = labels_all
            if args.subjects:
                pooled_labels = np.full_like(labels_all, -1)
                pooled_labels[args.subjects] = labels_all[args.subjects]
            summary = run_pooled(
                args, cache, features, pooled_labels, device, out, epochs, folds
            )
            write_json(out / "summary.json", summary)
            logger.info("Summary: %s", json.dumps(summary, ensure_ascii=False))
            return out

        fold_rows, subject_rows, history_rows, prediction_rows, split_manifest = [], [], [], [], {}
        start = time.monotonic()
        for subject in subjects:
            labels = labels_all[subject]
            splits = split_subject(labels, args.protocol, args.seed, folds=folds)
            split_manifest[cache.subject_ids[subject]] = [
                {"train": train, "test": test, "validation": validation}
                for train, test, validation in splits
            ]
            fold_scores = []
            for fold, (train, test, validation) in enumerate(splits):
                train_features = stack_trials(features[subject], train)
                test_features = stack_trials(features[subject], test)
                train_features, test_features = standardize(
                    train_features, test_features, args.normalize
                )
                metrics, history, extra = train_fold(
                    train_features,
                    labels[train],
                    test_features,
                    labels[test],
                    selection="last" if args.selection == "test" and args.smoke else args.selection,
                    val_trials=args.val_trials,
                    epochs=epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay,
                    augment=args.augment,
                    mixup=args.mixup,
                    device=device,
                    seed=args.seed + fold,
                    n_chans=features.shape[3],
                    n_bands=features.shape[4],
                    stop_patience=args.stop_patience,
                )
                row = {
                    "subject": cache.subject_ids[subject],
                    "fold": fold,
                    "train_trials": len(train),
                    "test_trials": len(test),
                    "train_windows": len(train) * features.shape[2],
                    "test_windows": len(test) * features.shape[2],
                    **{k: v for k, v in metrics.items() if not k.endswith("probability") and not k.endswith("target")},
                    "n_parameters": extra["n_parameters"],
                }
                fold_rows.append(row)
                fold_scores.append(row)
                history_rows.extend(
                    {
                        "subject": cache.subject_ids[subject],
                        "fold": fold,
                        **record,
                    }
                    for record in history
                )
                for index, (probability, target) in enumerate(
                    zip(metrics["trial_probability"], metrics["trial_target"])
                ):
                    prediction_rows.append(
                        {
                            "subject": cache.subject_ids[subject],
                            "fold": fold,
                            "trial_index": test[index],
                            "label": int(target),
                            "prob_high": float(probability),
                            "prediction": int(probability >= 0.5),
                        }
                    )
                logger.info(
                    "%s s%02d fold %d | window_acc=%.4f trial_acc=%.4f F1=%.4f epoch=%d",
                    run_id,
                    subject + 1,
                    fold,
                    metrics["window_accuracy"],
                    metrics["trial_accuracy"],
                    metrics["trial_macro_f1"],
                    metrics["selected_epoch"],
                )
                # Keep partial results if a long run is interrupted.
                write_csv(out / "per_fold.csv", fold_rows)
                write_csv(out / "history.csv", history_rows)
                write_csv(out / "trial_predictions.csv", prediction_rows)
            subject_rows.append(
                {
                    "subject": cache.subject_ids[subject],
                    "folds": len(fold_scores),
                    "window_accuracy": float(np.mean([r["window_accuracy"] for r in fold_scores])),
                    "window_accuracy_std": float(
                        np.std([r["window_accuracy"] for r in fold_scores], ddof=1)
                        if len(fold_scores) > 1
                        else 0.0
                    ),
                    "trial_accuracy": float(np.mean([r["trial_accuracy"] for r in fold_scores])),
                    "trial_macro_f1": float(np.mean([r["trial_macro_f1"] for r in fold_scores])),
                }
            )
        write_json(out / "splits.json", split_manifest)
        write_csv(out / "per_fold.csv", fold_rows)
        write_csv(out / "per_subject.csv", subject_rows)
        write_csv(out / "history.csv", history_rows)
        write_csv(out / "trial_predictions.csv", prediction_rows)
        def summarize(name: str) -> dict:
            values = [row[name] for row in subject_rows]
            return {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n": len(values),
            }

        summary = {
            "run_id": run_id,
            "status": "completed",
            "protocol": args.protocol,
            "task": args.task,
            "normalize": args.normalize,
            "selection": args.selection,
            "epochs": epochs,
            "subjects": len(subject_rows),
            "window_accuracy": summarize("window_accuracy"),
            "trial_accuracy": summarize("trial_accuracy"),
            "trial_macro_f1": summarize("trial_macro_f1"),
            "elapsed_sec": time.monotonic() - start,
        }
        write_json(out / "summary.json", summary)
        logger.info("Summary: %s", json.dumps(summary, ensure_ascii=False))
    finally:
        logger.removeHandler(handler)
        handler.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data/processed/deap")
    parser.add_argument("--features", default="data/processed/deap/fat/features.npy")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="repo6_4")
    parser.add_argument("--task", choices=("valence", "arousal"), default="valence")
    parser.add_argument("--normalize", choices=NORMALIZATIONS, default="combined")
    parser.add_argument("--selection", choices=SELECTIONS, default="test")
    parser.add_argument("--subjects", type=int, nargs="+", help="Zero-based subject indices")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--limit-folds", type=int, default=0, help="Run only the first N folds")
    parser.add_argument("--val-trials", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--mixup", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-patience", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root", type=Path, default=Path("runs/exp-003"))
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.protocol == "bp":
        parser.error("FAT under BP splits is run through the standard benchmark entry point")
    if args.protocol == "pooled10fold" and args.normalize in ("combined", "train"):
        args.normalize = f"subject_{args.normalize}"
    if args.protocol != "pooled10fold" and args.normalize.startswith(("subject_", "global_")):
        parser.error("subject_* and global_* normalization are only defined for pooled splits")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run(args)
    write_manifest(out)
    print(out)


if __name__ == "__main__":
    main()
