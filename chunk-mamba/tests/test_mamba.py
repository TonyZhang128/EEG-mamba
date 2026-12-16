from __future__ import annotations

import pytest
import torch

from chunk_mamba.mamba import GlobalMambaBlock, LocalMambaBlock, selective_scan


@pytest.mark.parametrize("length", [2, 3, 5, 8, 11])
def test_selective_scan_parallel_matches_sequential(length: int) -> None:
    torch.manual_seed(length)
    batch, dim, state = 2, 3, 4
    x = torch.randn(batch, length, dim, dtype=torch.float64)
    dt = torch.nn.functional.softplus(
        torch.randn(batch, length, dim, dtype=torch.float64)
    )
    a = -torch.arange(1, state + 1, dtype=torch.float64).repeat(dim, 1)
    b = torch.randn(batch, length, state, dtype=torch.float64)
    c = torch.randn(batch, length, state, dtype=torch.float64)
    d = torch.randn(dim, dtype=torch.float64)

    parallel = selective_scan(x, dt, a, b, c, d, use_parallel_scan=True)
    sequential = selective_scan(x, dt, a, b, c, d, use_parallel_scan=False)
    torch.testing.assert_close(parallel, sequential, rtol=1e-12, atol=1e-12)


def _loss(output: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (output * probe).sum() + output.square().mean()


def test_local_mamba_parallel_matches_sequential_with_gradients() -> None:
    torch.manual_seed(12)
    parallel = LocalMambaBlock(8, d_state=4, expand=2, use_parallel_scan=True).double()
    sequential = LocalMambaBlock(8, d_state=4, expand=2, use_parallel_scan=False).double()
    sequential.load_state_dict(parallel.state_dict())

    x_parallel = torch.randn(5, 4, 3, 7, 8, dtype=torch.float64, requires_grad=True)
    x_sequential = x_parallel.detach().clone().requires_grad_()
    probe = torch.randn(5, 4, 3, 7, 8, dtype=torch.float64)

    loss_parallel = _loss(parallel(x_parallel), probe)
    loss_sequential = _loss(sequential(x_sequential), probe)
    torch.testing.assert_close(loss_parallel, loss_sequential, rtol=1e-11, atol=1e-12)

    grad_x_parallel = torch.autograd.grad(loss_parallel, x_parallel, retain_graph=True)[0]
    grad_x_sequential = torch.autograd.grad(loss_sequential, x_sequential, retain_graph=True)[0]
    torch.testing.assert_close(grad_x_parallel, grad_x_sequential, rtol=1e-10, atol=1e-11)

    named_parallel = dict(parallel.named_parameters())
    for name, parameter in sequential.named_parameters():
        grad_parallel = torch.autograd.grad(
            loss_parallel, named_parallel[name], retain_graph=True, allow_unused=True
        )[0]
        grad_sequential = torch.autograd.grad(
            loss_sequential, parameter, retain_graph=True, allow_unused=True
        )[0]
        if grad_parallel is None:
            assert grad_sequential is None
        else:
            torch.testing.assert_close(
                grad_parallel, grad_sequential, rtol=1e-9, atol=1e-10
            )


def test_local_mamba_is_causal() -> None:
    torch.manual_seed(3)
    block = LocalMambaBlock(6, d_state=4, d_conv=4, use_parallel_scan=True).double().eval()
    x = torch.randn(2, 5, 9, 6, dtype=torch.float64)
    changed = x.clone()
    changed[..., 5:, :] += 10.0
    with torch.no_grad():
        original = block(x)
        perturbed = block(changed)
    torch.testing.assert_close(original[..., :5, :], perturbed[..., :5, :])
    assert not torch.allclose(original[..., 5:, :], perturbed[..., 5:, :])


def test_global_mamba_accepts_external_delta_and_is_causal() -> None:
    torch.manual_seed(4)
    block = GlobalMambaBlock(8, d_state=4, expand=2, use_parallel_scan=True).double().eval()
    x = torch.randn(6, 7, 8, dtype=torch.float64)
    dt = torch.nn.functional.softplus(torch.randn(6, 7, 16, dtype=torch.float64))
    changed_x = x.clone()
    changed_dt = dt.clone()
    changed_x[:, 4:] += 3.0
    changed_dt[:, 4:] *= 0.25
    with torch.no_grad():
        original = block(x, dt)
        perturbed = block(changed_x, changed_dt)
    torch.testing.assert_close(original[:, :4], perturbed[:, :4])
    assert not torch.allclose(original[:, 4:], perturbed[:, 4:])
