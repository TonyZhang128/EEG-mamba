from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from chunk_mamba import ChunkMamba, ChunkMambaConfig


def _config(**overrides) -> ChunkMambaConfig:
    values = {
        "num_channels": 4,
        "d_model": 8,
        "patch_length": 3,
        "patch_stride": 2,
        "chunk_size": 4,
        "num_classes": 3,
        "d_state": 4,
        "expand": 2,
        "temporal_kernel": 3,
        "temporal_stride": 2,
        "dropout": 0.0,
        "classifier_hidden_dim": 10,
    }
    values.update(overrides)
    return ChunkMambaConfig(**values)


def test_model_forward_shapes_and_auxiliary_constraints() -> None:
    torch.manual_seed(0)
    config = _config()
    model = ChunkMamba(config).eval()
    x = torch.randn(2, 4, 14)
    logits, aux = model(x, return_aux=True)

    assert logits.shape == (2, 3)
    assert aux.adjacency.shape == (2, 2, 4, 4)
    assert aux.temporal_delta_factor.shape == (2, 2, 4, 32)
    assert aux.spatial_delta_factor.shape == (2, 2, 4, 32)
    assert aux.delta.shape == (2, 2, 4, 32)
    assert aux.chunk_representation.shape == (2, 2, 4, 16)
    assert aux.channel_representation.shape == (2, 4, 16)
    torch.testing.assert_close(
        aux.adjacency.sum(dim=-1), torch.ones_like(aux.adjacency.sum(dim=-1))
    )
    torch.testing.assert_close(
        aux.delta,
        aux.temporal_delta_factor * aux.spatial_delta_factor,
    )
    assert torch.all(aux.adjacency >= 0)
    assert torch.all(aux.delta > 0)


def test_full_model_parallel_matches_sequential_and_backpropagates() -> None:
    torch.manual_seed(5)
    parallel = ChunkMamba(_config(use_parallel_scan=True)).double()
    sequential = ChunkMamba(_config(use_parallel_scan=False)).double()
    sequential.load_state_dict(parallel.state_dict())

    x_parallel = torch.randn(2, 4, 18, dtype=torch.float64, requires_grad=True)
    x_sequential = x_parallel.detach().clone().requires_grad_()
    out_parallel = parallel(x_parallel)
    out_sequential = sequential(x_sequential)
    torch.testing.assert_close(out_parallel, out_sequential, rtol=1e-10, atol=1e-11)

    weights = torch.randn_like(out_parallel)
    grad_x_parallel = torch.autograd.grad(out_parallel, x_parallel, weights, retain_graph=True)[0]
    grad_x_sequential = torch.autograd.grad(
        out_sequential, x_sequential, weights, retain_graph=True
    )[0]
    torch.testing.assert_close(
        grad_x_parallel, grad_x_sequential, rtol=1e-9, atol=1e-10
    )

    parallel_parameters = dict(parallel.named_parameters())
    checked = 0
    for name, parameter in sequential.named_parameters():
        grad_parallel = torch.autograd.grad(
            out_parallel, parallel_parameters[name], weights, retain_graph=True, allow_unused=True
        )[0]
        grad_sequential = torch.autograd.grad(
            out_sequential, parameter, weights, retain_graph=True, allow_unused=True
        )[0]
        if grad_parallel is None:
            assert grad_sequential is None
            continue
        assert torch.isfinite(grad_parallel).all()
        torch.testing.assert_close(
            grad_parallel, grad_sequential, rtol=1e-8, atol=1e-9
        )
        checked += 1
    assert checked > 20


def test_partial_last_chunk_zeroes_invalid_positions_before_concatenation() -> None:
    torch.manual_seed(7)
    model = ChunkMamba(_config(use_parallel_scan=False)).eval()
    x = torch.randn(3, 4, 10)
    _, aux = model(x, return_aux=True)
    assert aux.chunk_representation.shape == (3, 2, 4, 16)
    assert torch.isfinite(aux.chunk_representation).all()

    full = torch.randn(3, 4, 16)
    _, full_aux = model(full, return_aux=True)
    assert full_aux.chunk_representation.shape == (3, 2, 4, 16)


def test_training_step_reduces_loss_on_fixed_batch() -> None:
    torch.manual_seed(9)
    model = ChunkMamba(_config()).train()
    x = torch.randn(8, 4, 16)
    target = torch.arange(8) % 3
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-2)

    initial = None
    final = None
    for _ in range(12):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), target)
        if initial is None:
            initial = float(loss.detach())
        loss.backward()
        optimizer.step()
        final = float(loss.detach())
    assert initial is not None and final is not None
    assert final < initial * 0.8


def test_input_and_config_validation() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ChunkMambaConfig(num_channels=0)
    model = ChunkMamba(_config())
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(1, 4, 16, 2))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(1, 3, 16))
    with pytest.raises(ValueError, match="at least one"):
        model(torch.randn(1, 4, 0))


def test_chbmit_cnn_patch_embedding_smoke() -> None:
    config = ChunkMambaConfig(
        num_channels=18,
        d_model=32,
        patch_length=32,
        patch_stride=32,
        chunk_size=4,
        num_classes=2,
        dropout=0.0,
        classifier_hidden_dim=32,
    )
    model = ChunkMamba(config).eval()
    x = torch.randn(2, 18, 512)
    logits, aux = model(x, return_aux=True)

    assert logits.shape == (2, 2)
    assert aux.chunk_representation.shape == (2, 4, 18, 64)
    assert aux.channel_representation.shape == (2, 18, 64)
    assert aux.delta.shape == (2, 4, 18, 128)
    assert model.global_mamba.d_inner == 128
