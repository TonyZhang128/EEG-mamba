"""Small real-data pilot for Chunk-Mamba on CHB-MIT A3 windows."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNK_MAMBA_ROOT = PROJECT_ROOT / "chunk-mamba"
for path in (PROJECT_ROOT, CHUNK_MAMBA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from chunk_mamba import ChunkMamba, ChunkMambaConfig  # noqa: E402

from src.common.preprocess.arms import zscore_windows  # noqa: E402
from src.tasks.seizure.evobrain.dataset import (  # noqa: E402
    CHBMITEvoBrainDataset,
    EvoBrainDataSpec,
    load_valid_index,
)
from src.tasks.seizure.evobrain.upstream_loader import _choose_class_balanced  # noqa: E402

DEFAULT_STORE = PROJECT_ROOT / "data/chbmit/store/chbmit-primary-v1/eeg.zarr"
DEFAULT_INDEX = (
    PROJECT_ROOT
    / "data/chbmit/preprocessed/20261208-chbmit-primary-full-preprocess/index.parquet"
)
DEFAULT_MASK = (
    PROJECT_ROOT
    / "data/chbmit/preprocessed/20261208-chbmit-primary-full-preprocess/masks/A3.parquet"
)
DEFAULT_SPLITS = (
    PROJECT_ROOT
    / "data/chbmit/preprocessed/20261208-chbmit-primary-cv/splits/cv.json"
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_bipolar_windows(
    frame,
    spec: EvoBrainDataSpec,
    segment_cache: dict[tuple[str, str], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Load A3-zscored windows without the CMamba 19-node graph projection."""
    frame = frame.sort_values(
        ["recording_id", "segment_id", "start"],
        kind="stable",
    ).reset_index(drop=True)
    source = CHBMITEvoBrainDataset(spec, frame)
    windows = np.empty((len(frame), 18, 512), dtype=np.float32)
    labels = frame["label"].to_numpy(dtype=np.int64)
    for index, row in frame.iterrows():
        key = (str(row["recording_id"]), str(row["segment_id"]))
        if key not in segment_cache:
            segment_cache[key] = source._segment(*key)
        segment = segment_cache[key]
        start = int(row["start"])
        stop = int(row["end"])
        windows[index] = zscore_windows(
            segment[:, start:stop][np.newaxis], eps=1e-6
        )[0]
        if (index + 1) % 50 == 0 or index + 1 == len(frame):
            print(f"loaded {index + 1}/{len(frame)} windows", flush=True)
    return windows, labels


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


@torch.inference_mode()
def _predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    labels = []
    probabilities = []
    total_loss = 0.0
    total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        total_loss += float(criterion(logits, targets))
        total += targets.numel()
        labels.append(targets.cpu().numpy())
        probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return (
        np.concatenate(labels),
        np.concatenate(probabilities),
        total_loss / max(1, total),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--patch-length", type=int, default=32)
    parser.add_argument("--patch-stride", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--mask", type=Path, default=DEFAULT_MASK)
    parser.add_argument("--splits-json", type=Path, default=DEFAULT_SPLITS)
    args = parser.parse_args()

    _seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    spec = EvoBrainDataSpec(
        store_path=args.store.resolve(),
        index_path=args.index.resolve(),
        mask_path=args.mask.resolve(),
    )
    meta = load_valid_index(spec.index_path, spec.mask_path)
    folds = json.loads(args.splits_json.read_text(encoding="utf-8"))["folds"]
    fold_record = next(
        row
        for row in folds
        if int(row["repeat"]) == args.repeat and int(row["fold"]) == args.fold
    )
    offset = args.repeat * 10 + args.fold
    dev_indices = _choose_class_balanced(
        meta,
        list(fold_record["train_units"]),
        per_class=args.per_class,
        seed=1701 + offset,
    )
    dev_ids = set(meta.iloc[dev_indices]["window_id"].astype(str))
    train_indices = _choose_class_balanced(
        meta,
        list(fold_record["train_units"]),
        per_class=args.per_class,
        seed=2701 + offset,
        excluded_ids=dev_ids,
    )
    test_indices = _choose_class_balanced(
        meta,
        list(fold_record["test_units"]),
        per_class=args.per_class,
        seed=3701 + offset,
    )
    frames = {
        "train": meta.iloc[train_indices],
        "dev": meta.iloc[dev_indices],
        "test": meta.iloc[test_indices],
    }

    started = time.perf_counter()
    segment_cache: dict[tuple[str, str], np.ndarray] = {}
    arrays = {
        split: _load_bipolar_windows(frame, spec, segment_cache)
        for split, frame in frames.items()
    }
    loaders = {
        split: DataLoader(
            TensorDataset(
                torch.from_numpy(arrays[split][0]),
                torch.from_numpy(arrays[split][1]),
            ),
            batch_size=args.batch_size,
            shuffle=split == "train",
            num_workers=0,
        )
        for split in ("train", "dev", "test")
    }

    config = ChunkMambaConfig(
        num_channels=18,
        d_model=args.d_model,
        patch_length=args.patch_length,
        patch_stride=args.patch_stride,
        chunk_size=args.chunk_size,
        num_classes=2,
        dropout=args.dropout,
    )
    model = ChunkMamba(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    best_dev_auroc = -1.0
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        seen = 0
        for inputs, targets in loaders["train"]:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.detach()) * targets.numel()
            seen += targets.numel()

        dev_true, dev_prob, dev_loss = _predict(model, loaders["dev"], device)
        dev_metrics = _metrics(dev_true, dev_prob)
        row = {
            "epoch": epoch,
            "train_loss": train_loss / seen,
            "dev_loss": dev_loss,
            **dev_metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if dev_metrics["auroc"] > best_dev_auroc:
            best_dev_auroc = dev_metrics["auroc"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)
    train_true, train_prob, train_loss = _predict(model, loaders["train"], device)
    dev_true, dev_prob, dev_loss = _predict(model, loaders["dev"], device)
    test_true, test_prob, test_loss = _predict(model, loaders["test"], device)
    elapsed = time.perf_counter() - started
    summary = {
        "model": "ChunkMamba",
        "pilot": "small balanced real-data subset; not a formal benchmark result",
        "repeat": args.repeat,
        "fold": args.fold,
        "per_class": args.per_class,
        "train_units": list(fold_record["train_units"]),
        "test_units": list(fold_record["test_units"]),
        "windows": {split: int(len(arrays[split][1])) for split in arrays},
        "positive_windows": {
            split: int(arrays[split][1].sum()) for split in arrays
        },
        "input_shape": list(arrays["train"][0].shape[1:]),
        "model_shape": {
            "patches": 16,
            "chunks": 16 // args.chunk_size,
            "global_feature_dim": model.chunk_feature_dim,
            "global_inner_dim": model.d_inner,
        },
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "config": vars(args)
        | {
            "store": str(args.store),
            "index": str(args.index),
            "mask": str(args.mask),
            "splits_json": str(args.splits_json),
        },
        "best_epoch": best_epoch,
        "best_dev_auroc": best_dev_auroc,
        "elapsed_seconds": elapsed,
        "peak_vram_mib": (
            float(torch.cuda.max_memory_allocated(device) / 1024**2)
            if device.type == "cuda"
            else 0.0
        ),
        "train": {"loss": train_loss, **_metrics(train_true, train_prob)},
        "dev": {"loss": dev_loss, **_metrics(dev_true, dev_prob)},
        "test": {"loss": test_loss, **_metrics(test_true, test_prob)},
        "history": history,
    }
    print("SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
