from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.common.models.eegmamba import EEGMamba, EEGMambaClassifier, RMSNormGated, ssd

CHECKPOINT = Path("data/pretrained/eegmamba/pretrained_EEGMamba.pth")


def _naive_ssd(x, dt, a, b, c):
    """Per-step recurrence used as the SSD ground truth."""
    batch, length, heads, headdim = x.shape
    state = torch.zeros(batch, heads, headdim, b.shape[-1])
    outputs = []
    for t in range(length):
        alpha = torch.exp(a[None, :] * dt[:, t])  # (batch, heads)
        state = alpha[..., None, None] * state + x[:, t, :, :, None] * b[:, t, :, None, :]
        outputs.append(torch.einsum("bhpn,bhn->bhp", state, c[:, t]))
    return torch.stack(outputs, dim=1)


def test_ssd_matches_sequential_recurrence():
    torch.manual_seed(0)
    batch, length, heads, headdim, state = 2, 13, 3, 4, 5
    x = torch.randn(batch, length, heads, headdim)
    dt = torch.rand(batch, length, heads) * 0.1
    a = -torch.rand(heads)
    b = torch.randn(batch, length, heads, state)
    c = torch.randn(batch, length, heads, state)
    expected = _naive_ssd(x * dt[..., None], dt, a, b, c)
    for chunk in (4, 5, 64):
        actual = ssd(x * dt[..., None], dt, a, b, c, chunk)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_gated_rmsnorm_gates_before_norm_by_default():
    """mamba_ssm's norm_before_gate=False applies silu(z) before the RMS norm."""
    torch.manual_seed(0)
    model = RMSNormGated(6, eps=1e-5)
    x = torch.randn(2, 3, 6)
    gate = torch.randn(2, 3, 6)
    gated = x * F.silu(gate)
    expected = model.weight * gated * torch.rsqrt(gated.pow(2).mean(-1, keepdim=True) + model.eps)
    torch.testing.assert_close(model(x, gate), expected)


def test_chunk_size_does_not_change_output():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 8, 200)
    model = EEGMamba(in_dim=200, d_model=200, n_layer=1, headdim=50, d_state=64, chunk_size=4)
    other = EEGMamba(in_dim=200, d_model=200, n_layer=1, headdim=50, d_state=64, chunk_size=16)
    other.load_state_dict(model.state_dict())
    outputs = []
    for current in (model, other):
        current.eval()
        with torch.no_grad():
            outputs.append(current(x))
    torch.testing.assert_close(outputs[0], outputs[1], atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="EEGMamba checkpoint not downloaded")
def test_released_checkpoint_loads_strictly_and_runs():
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = EEGMamba(in_dim=200, d_model=200, n_layer=12, headdim=50, d_state=64, chunk_size=64)
    model.load_state_dict(state, strict=True)
    model.eval()
    x = torch.randn(1, 2, 8, 200)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 2, 8, 200)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not CHECKPOINT.is_file(), reason="EEGMamba checkpoint not downloaded")
def test_classifier_forward_backward_with_frozen_backbone():
    model = EEGMambaClassifier(
        n_chans=2,
        n_outputs=2,
        n_times=1280,
        sfreq=128,
        checkpoint=CHECKPOINT,
        n_layer=12,
        chunk_size=64,
        frozen=True,
    )
    x = torch.randn(2, 2, 1280)
    logits = model(x)
    assert logits.shape == (2, 2)
    logits.sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.classifier.weight.grad is not None
