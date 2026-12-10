import torch

from src.common.models.lstm import LSTMClassifier
from src.common.models.mamba import MambaClassifier


def _count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_lstm_forward_backward() -> None:
    model = LSTMClassifier()
    x = torch.randn(2, 32, 1024)
    logits = model(x)
    assert logits.shape == (2, 2)
    logits.sum().backward()
    assert any(p.grad is not None for p in model.parameters())
    assert _count_parameters(model) < 1_000_000


def test_mamba_forward_backward() -> None:
    model = MambaClassifier()
    x = torch.randn(2, 32, 1024)
    logits = model(x)
    assert logits.shape == (2, 2)
    logits.sum().backward()
    assert any(p.grad is not None for p in model.parameters())
    assert _count_parameters(model) < 1_000_000
