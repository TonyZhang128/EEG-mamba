from __future__ import annotations

import pytest
import torch

from chunk_mamba.pscan import pscan


def _sequential_reference(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    hidden = torch.zeros_like(x[:, 0])
    outputs = []
    for step in range(x.size(1)):
        hidden = a[:, step] * hidden + x[:, step]
        outputs.append(hidden)
    return torch.stack(outputs, dim=1)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 7, 8, 9, 17])
def test_pscan_matches_sequential_forward_and_backward(length: int) -> None:
    torch.manual_seed(length)
    base_a = torch.sigmoid(torch.randn(2, length, 3, 4, dtype=torch.float64))
    base_x = torch.randn(2, length, 3, 4, dtype=torch.float64)
    grad = torch.randn_like(base_x)

    a_parallel = base_a.clone().requires_grad_()
    x_parallel = base_x.clone().requires_grad_()
    actual = pscan(a_parallel, x_parallel)

    a_reference = base_a.clone().requires_grad_()
    x_reference = base_x.clone().requires_grad_()
    expected = _sequential_reference(a_reference, x_reference)

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual_grads = torch.autograd.grad(actual, (a_parallel, x_parallel), grad)
    expected_grads = torch.autograd.grad(expected, (a_reference, x_reference), grad)
    torch.testing.assert_close(actual_grads[0], expected_grads[0], rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(actual_grads[1], expected_grads[1], rtol=1e-11, atol=1e-12)


def test_pscan_handles_non_contiguous_inputs() -> None:
    torch.manual_seed(0)
    a = torch.sigmoid(torch.randn(2, 3, 5, 4, dtype=torch.float64)).transpose(1, 2)
    x = torch.randn(2, 3, 5, 4, dtype=torch.float64).transpose(1, 2)
    assert not a.is_contiguous()
    assert not x.is_contiguous()
    actual = pscan(a, x)
    expected = _sequential_reference(a, x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_pscan_rejects_empty_sequence() -> None:
    empty = torch.empty(1, 0, 2, 3)
    with pytest.raises(ValueError, match="non-empty"):
        pscan(empty, empty)
