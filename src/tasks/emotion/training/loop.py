from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import nn

from src.common.evaluation.metrics import compute_metrics
from src.common.models.lstm import LSTMClassifier
from src.common.models.mamba import MambaClassifier
from src.common.utils.seed import set_seed
from src.tasks.emotion.dataset.deap import FoldTensors


@dataclass
class FoldResult:
    metrics: dict[str, float]
    train_losses: list[float]
    test_loss: float
    elapsed_sec: float


def build_model(model_cfg: dict) -> nn.Module:
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    if name == "lstm":
        return LSTMClassifier(**cfg)
    if name == "mamba":
        return MambaClassifier(**cfg)
    raise ValueError(f"unknown model {name!r}")


def _forward_logits(
    model: nn.Module, x: torch.Tensor, device: torch.device, batch_size: int
) -> torch.Tensor:
    logits = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            logits.append(model(x[start : start + batch_size].to(device)).cpu())
    return torch.cat(logits, dim=0)


def train_and_evaluate(
    model_cfg: dict,
    fold: FoldTensors,
    train_cfg: dict,
    device: torch.device,
    seed: int,
) -> FoldResult:
    set_seed(seed)
    start_time = time.perf_counter()

    model = build_model(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    loss_fn = nn.CrossEntropyLoss()
    batch_size = int(train_cfg["batch_size"])
    epochs = int(train_cfg["epochs"])
    grad_clip = float(train_cfg["grad_clip"])

    n_train = len(fold.x_train)
    train_losses: list[float] = []
    for _epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n_train)
        total_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = permutation[start : start + batch_size]
            xb = fold.x_train[idx].to(device)
            yb = fold.y_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        train_losses.append(total_loss / n_train)

    test_logits = _forward_logits(model, fold.x_test, device, batch_size)
    test_loss = float(loss_fn(test_logits, fold.y_test).item())
    probs = torch.softmax(test_logits, dim=1)[:, 1].numpy()
    metrics = compute_metrics(fold.y_test.numpy(), probs)

    return FoldResult(
        metrics=metrics,
        train_losses=train_losses,
        test_loss=test_loss,
        elapsed_sec=time.perf_counter() - start_time,
    )
