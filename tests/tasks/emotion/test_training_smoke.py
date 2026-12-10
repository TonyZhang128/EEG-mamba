import numpy as np
import torch

from src.tasks.emotion.dataset.deap import FoldTensors
from src.tasks.emotion.training.loop import train_and_evaluate


def _synthetic_fold(n_train: int = 8, n_test: int = 4, channels: int = 32, length: int = 256):
    return FoldTensors(
        fold=0,
        x_train=torch.randn(n_train, channels, length),
        y_train=torch.randint(0, 2, (n_train,)),
        x_test=torch.randn(n_test, channels, length),
        y_test=torch.randint(0, 2, (n_test,)),
        train_index=np.arange(n_train),
        test_index=np.arange(n_test),
    )


def _train_cfg() -> dict:
    return {
        "epochs": 1,
        "batch_size": 4,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
    }


def test_lstm_training_smoke() -> None:
    result = train_and_evaluate(
        {
            "name": "lstm",
            "n_channels": 32,
            "d_model": 16,
            "hidden_size": 16,
            "num_layers": 1,
            "dropout": 0.0,
        },
        _synthetic_fold(),
        _train_cfg(),
        torch.device("cpu"),
        seed=0,
    )
    assert len(result.train_losses) == 1
    assert np.isfinite(result.test_loss)
    assert set(result.metrics) == {"accuracy", "macro_f1", "roc_auc"}


def test_mamba_training_smoke() -> None:
    result = train_and_evaluate(
        {
            "name": "mamba",
            "n_channels": 32,
            "d_model": 16,
            "n_layers": 1,
            "dt_rank": 1,
            "chunk_size": 64,
            "dropout": 0.0,
        },
        _synthetic_fold(),
        _train_cfg(),
        torch.device("cpu"),
        seed=0,
    )
    assert len(result.train_losses) == 1
    assert np.isfinite(result.test_loss)
    assert set(result.metrics) == {"accuracy", "macro_f1", "roc_auc"}
