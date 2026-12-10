import pytest
import torch

from src.common.modules.selective_scan import selective_scan


def _reference(x, dt, A, B, C, D=None):
    batch, dim, length = x.shape
    state = A.shape[1]
    h = torch.zeros(batch, dim, state)
    outputs = []
    for t in range(length):
        a = torch.exp(dt[:, :, t].unsqueeze(-1) * A[None])
        b = dt[:, :, t].unsqueeze(-1) * x[:, :, t].unsqueeze(-1) * B[:, :, t].unsqueeze(1)
        h = a * h + b
        outputs.append((h * C[:, :, t].unsqueeze(1)).sum(dim=-1))
    y = torch.stack(outputs, dim=-1)
    if D is not None:
        y = y + x * D[None, :, None]
    return y


@pytest.mark.parametrize("chunk_size", [1, 7, 16, 128])
def test_matches_reference(chunk_size: int) -> None:
    torch.manual_seed(0)
    batch, dim, length, state = 2, 8, 37, 4
    x = torch.randn(batch, dim, length)
    dt = torch.rand(batch, dim, length) * 0.1 + 1e-3
    A = -(torch.rand(dim, state) * 4 + 0.1)
    B = torch.randn(batch, state, length)
    C = torch.randn(batch, state, length)
    D = torch.randn(dim)

    actual = selective_scan(x, dt, A, B, C, D, chunk_size=chunk_size)
    expected = _reference(x, dt, A, B, C, D)
    assert actual.shape == (batch, dim, length)
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)


def test_gradients_are_finite() -> None:
    torch.manual_seed(1)
    batch, dim, length, state = 2, 4, 19, 3
    x = torch.randn(batch, dim, length, requires_grad=True)
    dt = (torch.rand(batch, dim, length) * 0.1 + 1e-3).detach().requires_grad_(True)
    A = (-(torch.rand(dim, state) * 2 + 0.1)).detach().requires_grad_(True)
    B = torch.randn(batch, state, length, requires_grad=True)
    C = torch.randn(batch, state, length, requires_grad=True)

    y = selective_scan(x, dt, A, B, C, chunk_size=8)
    y.sum().backward()
    for tensor in (x, dt, A, B, C):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_extreme_discretization_stays_finite() -> None:
    torch.manual_seed(2)
    batch, dim, length, state = 1, 4, 9, 3
    x = torch.randn(batch, dim, length)
    dt = torch.ones(batch, dim, length)
    A = torch.full((dim, state), -16.0)
    B = torch.randn(batch, state, length)
    C = torch.randn(batch, state, length)

    actual = selective_scan(x, dt, A, B, C, chunk_size=32)
    expected = _reference(x, dt, A, B, C)
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4)
