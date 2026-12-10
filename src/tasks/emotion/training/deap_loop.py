"""Validation-selected training for one DEAP subject or cohort split."""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.common.utils.seed import set_seed
from src.tasks.emotion.dataset.deap_benchmark import TrialWindowDataset
from src.tasks.emotion.evaluation.deap_metrics import binary_metrics

logger = logging.getLogger(__name__)


def _cache_cuda(
    dataset: TrialWindowDataset, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if device.type != "cuda":
        return None
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Leave space for model activations and other CUDA processes.
    if dataset.tensor_bytes > free_bytes // 4:
        return None
    try:
        x, y = dataset.tensors()
        return x.to(device), y.to(device)
    except torch.OutOfMemoryError:
        logger.warning("CUDA window cache ran out of memory, using minibatch transfers")
        return None


@torch.inference_mode()
def predict(
    model: nn.Module,
    dataset: TrialWindowDataset,
    batch_size: int,
    device: torch.device,
    *,
    cached: tuple[torch.Tensor, torch.Tensor] | None = None,
    include_rows: bool = True,
) -> tuple[dict, list[dict], np.ndarray]:
    model.eval()
    if cached is None:
        batches = (x.to(device) for x, _, _, _ in DataLoader(dataset, batch_size=batch_size))
    else:
        # Keep DataLoader's generator consumption and use contiguous slices for evaluation.
        sizes = DataLoader(range(len(dataset)), batch_size=batch_size)
        batches = (x for x, _ in zip(cached[0].split(batch_size), sizes))
    outputs = []
    for x in batches:
        logits = model(x)
        if logits.shape != (len(x), 2):
            raise RuntimeError(f"Invalid two-class logits: shape={tuple(logits.shape)}")
        outputs.append(logits if cached is not None else logits.cpu())
    logits = torch.cat(outputs).cpu()
    if not logits.isfinite().all():
        raise RuntimeError("Non-finite two-class logits")
    labels = torch.from_numpy(np.repeat(dataset.labels, dataset.n_windows)).long()
    total_loss = sum(
        nn.functional.cross_entropy(batch, target, reduction="sum").item()
        for batch, target in zip(logits.split(batch_size), labels.split(batch_size))
    )
    window_prob = logits.softmax(dim=1)[:, 1].numpy()
    decisions = window_prob >= 0.5
    prob = window_prob.reshape(len(dataset.trials), dataset.n_windows).mean(
        axis=1, dtype=np.float64
    )
    metrics = binary_metrics(dataset.labels, prob)
    metrics["window_loss"] = total_loss / len(dataset)
    metrics["window_accuracy"] = float(np.mean(labels.numpy() == decisions))
    rows = []
    if include_rows:
        rows = [
            {
                "trial_index": index // dataset.n_windows,
                "window_index": index % dataset.n_windows,
                "label": label,
                "prob_high": p,
                "prediction": int(prediction),
            }
            for index, (label, p, prediction) in enumerate(
                zip(labels.tolist(), window_prob.tolist(), decisions.tolist())
            )
        ]
    return metrics, rows, prob


def fit_candidate(
    model: nn.Module,
    train: TrialWindowDataset,
    validation: TrialWindowDataset,
    cfg: dict,
    device: torch.device,
    seed: int,
    *,
    on_epoch_end: Callable[[dict], None] | None = None,
) -> tuple[tuple[float, float], dict, list[dict]]:
    set_seed(seed)
    model.to(device)
    if cfg["optimizer"] != "AdamW":
        raise ValueError("BP-001 v2.0 uses AdamW")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = None
    if cfg["lr_patience"]:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=cfg["lr_patience"], factor=cfg["lr_factor"]
        )
    batch_size = cfg["batch_size"]
    train_cache = _cache_cuda(train, device)
    validation_cache = _cache_cuda(validation, device)
    loader = DataLoader(
        train if train_cache is None else range(len(train)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_score = (-float("inf"), -float("inf"))
    best = {}
    history = []
    stale_epochs = 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        batch_losses, batch_correct, batch_counts = [], [], []
        for batch in loader:
            if train_cache is None:
                x, y, _, _ = batch
                x, y = x.to(device), y.to(device)
            else:
                index = batch.to(device, non_blocking=True)
                x, y = (tensor.index_select(0, index) for tensor in train_cache)
            if train.raw and cfg["raw_noise_std"]:
                x = x + torch.randn_like(x) * cfg["raw_noise_std"]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            ce = nn.functional.cross_entropy(logits, y)
            loss = ce
            if cfg["l2_norm_penalty"]:
                loss = loss + cfg["l2_norm_penalty"] * sum(p.norm() for p in model.parameters())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg["grad_clip"],
                error_if_nonfinite=True,
            )
            optimizer.step()
            batch_losses.append(ce.detach())
            batch_correct.append(((logits[:, 1] >= logits[:, 0]).long() == y).sum())
            batch_counts.append(len(y))
        total_loss = sum(
            loss * count for loss, count in zip(torch.stack(batch_losses).tolist(), batch_counts)
        )
        correct = torch.stack(batch_correct).sum().item()
        val, _, _ = predict(
            model, validation, batch_size, device, cached=validation_cache, include_rows=False
        )
        score = (val["macro_f1"], -val["window_loss"])
        history.append(
            {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": total_loss / len(train),
                "train_accuracy": correct / len(train),
                "validation_loss": val["window_loss"],
                "validation_accuracy": val["window_accuracy"],
                "validation_trial_macro_f1": val["macro_f1"],
            }
        )
        if score > best_score:
            best_score = score
            stale_epochs = 0
            best = {
                "epoch": epoch,
                "model_state_dict": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
                "optimizer_state_dict": deepcopy(optimizer.state_dict()),
            }
        else:
            stale_epochs += 1
        if scheduler is not None:
            scheduler.step(val["macro_f1"])
        if on_epoch_end is not None:
            on_epoch_end(history[-1])
        if cfg["early_stopping_patience"] and stale_epochs >= cfg["early_stopping_patience"]:
            break
    return best_score, best, history
