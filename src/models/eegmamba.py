"""EEGMamba foundation-model baseline, MIT, wjq-learning/EEGMamba.

Copyright (c) 2025 Jiquan Wang. See src/third_party/EEGMamba.LICENSE.

Ports the released Mamba2 backbone to pure PyTorch so the published checkpoint runs on
CUDA, MPS and CPU without `mamba_ssm`'s CUDA/Triton kernels. Parameter names and the
forward computation follow `mamba_ssm` Mamba2 and the EEGMamba patch embedding; the
checkpoint is loaded strictly in tests.

EEGMamba patches EEG into 200-point (1 s at 200 Hz) tokens and processes the
(channel, patch) token sequence through 12 criss-cross Mamba2 blocks. The DEAP cache is
128 Hz, so the model linearly resamples each input window to 200 Hz internally.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from braindecode.models.base import EEGModuleMixin
from torch import nn

PATCH_SIZE = 200
PATCH_HZ = 200


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class RMSNormGated(nn.Module):
    """Mamba2's gated RMSNorm (`norm_before_gate=False`)."""

    def __init__(self, dim: int, eps: float = 1e-5, norm_before_gate: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.norm_before_gate = norm_before_gate

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        gate = F.silu(gate)
        if not self.norm_before_gate:
            x = x * gate
        x = self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x if not self.norm_before_gate else x * gate


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum with a causal mask; matches mamba_ssm's SSD reference."""
    length = x.shape[-1]
    x = x.unsqueeze(-1)  # (..., T, 1)
    x = x.expand(*x.shape[:-1], length)  # (..., T, T)
    lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~lower, 0)
    cumulative = torch.cumsum(x, dim=-2)
    causal = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device))
    return cumulative.masked_fill(~causal, -torch.inf)


def ssd(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Chunked state-space duality in PyTorch.

    x: (batch, length, heads, headdim); dt: (batch, length, heads);
    a: (heads,); b, c: (batch, length, heads, state).
    """
    batch, length, heads, headdim = x.shape
    pad = (chunk_size - length % chunk_size) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        b = F.pad(b, (0, 0, 0, 0, 0, pad))
        c = F.pad(c, (0, 0, 0, 0, 0, pad))
    padded = length + pad
    chunks = padded // chunk_size
    state = b.shape[-1]
    x = x.reshape(batch, chunks, chunk_size, heads, headdim)
    decay = (a[None, None, :] * dt).reshape(batch, chunks, chunk_size, heads)
    b = b.reshape(batch, chunks, chunk_size, heads, state)
    c = c.reshape(batch, chunks, chunk_size, heads, state)

    decay = decay.permute(0, 3, 1, 2)  # (batch, heads, chunks, chunk)
    decay_cumsum = torch.cumsum(decay, dim=-1)
    within = torch.exp(_segsum(decay))
    out = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, within, x)

    remaining = torch.exp(decay_cumsum[..., -1:] - decay_cumsum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, remaining, x)
    initial = torch.zeros_like(states[:, :1])
    states = torch.cat([initial, states], dim=1)
    chunk_decay = torch.exp(_segsum(F.pad(decay_cumsum[..., -1], (1, 0))))
    new_states = torch.einsum("bhzc,bchpn->bzhpn", chunk_decay, states)
    states = new_states[:, :-1]
    out = out + torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(decay_cumsum))
    return out.reshape(batch, padded, heads, headdim)[:, :length]


class Mamba2(nn.Module):
    """Mamba2 mixer with mamba_ssm-compatible parameter names and dimensions."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 50,
        ngroups: int = 1,
        chunk_size: int = 64,
        rmsnorm: bool = True,
        norm_before_gate: bool = False,
        conv_bias: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.ngroups = ngroups
        self.chunk_size = chunk_size
        self.rmsnorm = rmsnorm
        if self.d_inner % headdim:
            raise ValueError("d_inner must be divisible by headdim")

        d_in_proj = 2 * self.d_inner + 2 * ngroups * d_state + self.nheads
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=bias)
        conv_dim = self.d_inner + 2 * ngroups * d_state
        self.conv1d = nn.Conv1d(
            conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1, bias=conv_bias
        )
        self.act = nn.SiLU()
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.A_log = nn.Parameter(torch.zeros(self.nheads))
        self.D = nn.Parameter(torch.ones(self.nheads))
        if rmsnorm:
            self.norm = RMSNormGated(self.d_inner, norm_before_gate=norm_before_gate)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch, length, _ = u.shape
        z, x, b, c, dt = torch.split(
            self.in_proj(u),
            [
                self.d_inner,
                self.d_inner,
                self.ngroups * self.d_state,
                self.ngroups * self.d_state,
                self.nheads,
            ],
            dim=-1,
        )
        xbc = torch.cat([x, b, c], dim=-1).transpose(1, 2)
        xbc = self.act(self.conv1d(xbc)).transpose(1, 2)[:, : -(self.d_conv - 1)]
        x, b, c = torch.split(
            xbc,
            [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )
        x = x.reshape(batch, length, self.nheads, self.headdim)
        b = b.reshape(batch, length, self.ngroups, self.d_state).expand(-1, -1, self.nheads, -1)
        c = c.reshape(batch, length, self.ngroups, self.d_state).expand(-1, -1, self.nheads, -1)
        dt = F.softplus(dt + self.dt_bias)
        a = -torch.exp(self.A_log.float())
        y = ssd(x * dt.unsqueeze(-1), dt, a, b, c, self.chunk_size)
        y = y + self.D[None, None, :, None] * x
        y = y.reshape(batch, length, self.d_inner)
        if self.rmsnorm:
            y = self.norm(y, z)
        return self.out_proj(y)


class Block(nn.Module):
    """Pre-norm residual block matching mamba_ssm's Block (no MLP in EEGMamba)."""

    def __init__(self, d_model: int, mixer: nn.Module, residual_in_fp32: bool = True) -> None:
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.norm = RMSNorm(d_model)
        self.mixer = mixer

    def forward(
        self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states + residual if residual is not None else hidden_states
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
        return self.mixer(hidden_states), residual


class MixerModel(nn.Module):
    """EEGMamba encoder: criss-cross Mamba2 layers plus a final RMSNorm."""

    def __init__(self, d_model: int, n_layer: int, ssm_cfg: dict | None = None) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Block(d_model, Mamba2(d_model, **(ssm_cfg or {}))) for _ in range(n_layer)]
        )
        self.norm_f = RMSNorm(d_model)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(hidden_states, residual)
            hidden_states = hidden_states.flip(1)
            residual = residual.flip(1)
        residual = hidden_states + residual if residual is not None else hidden_states
        return self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))


class PatchEmbedding(nn.Module):
    """Time-domain and spectral patch embeddings from the released EEGMamba."""

    def __init__(self, in_dim: int, out_dim: int, d_model: int) -> None:
        super().__init__()
        rounds = (in_dim + 2 * 24 - 49) // 25 + 1
        if d_model != 25 * rounds:
            raise ValueError(f"d_model={d_model} does not match {in_dim}-point patches")
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(d_model, d_model, (7, 7), padding=(3, 3), groups=d_model, bias=False)
        )
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(1, 25, (1, 49), stride=(1, 25), padding=(0, 24), bias=False),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(in_dim // 2 + 1, d_model, bias=False), nn.Dropout(0.1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, patches, patch_size = x.shape
        # (b, c, l, d) -> (b, d, c, l) -> (b, c*l, d) -> (b, 1, c*l, d)
        time_x = x.permute(0, 3, 1, 2).reshape(batch, channels * patches, patch_size)
        time_emb = self.proj_in(time_x.unsqueeze(1))
        time_emb = time_emb.permute(0, 2, 1, 3).reshape(batch, channels, patches, self.d_model)
        spectral = torch.abs(torch.fft.rfft(x, dim=-1, norm="forward"))
        patch_emb = time_emb + self.spectral_proj(spectral)
        positional = self.positional_encoding(patch_emb.permute(0, 3, 1, 2))
        return patch_emb + positional.permute(0, 2, 3, 1)


class EEGMamba(nn.Module):
    def __init__(
        self,
        in_dim: int = PATCH_SIZE,
        out_dim: int = 200,
        d_model: int = 200,
        n_layer: int = 12,
        headdim: int = 50,
        d_state: int = 64,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.patch_embedding = PatchEmbedding(in_dim, out_dim, d_model)
        self.encoder = MixerModel(
            d_model,
            n_layer,
            ssm_cfg={"headdim": headdim, "d_state": d_state, "chunk_size": chunk_size},
        )
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, patches, _ = x.shape
        hidden = self.patch_embedding(x).reshape(batch, channels * patches, -1)
        hidden = self.encoder(hidden)
        hidden = hidden.reshape(batch, channels, patches, -1)
        return self.proj_out(hidden)


class EEGMambaClassifier(EEGModuleMixin, nn.Module):
    """Raw-EEG baseline: full-trial EEGMamba encoder with a pooled linear head."""

    def __init__(
        self,
        *,
        n_chans: int,
        n_outputs: int,
        n_times: int,
        sfreq: int,
        checkpoint: str | Path | None,
        patch_hz: int = PATCH_HZ,
        patch_size: int = PATCH_SIZE,
        d_model: int = 200,
        n_layer: int = 12,
        headdim: int = 50,
        d_state: int = 64,
        chunk_size: int = 64,
        frozen: bool = False,
    ) -> None:
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq)
        self.patch_size = patch_size
        self.target_times = round(n_times * patch_hz / sfreq)
        if self.target_times % patch_size:
            raise ValueError(f"{self.target_times} resampled points do not form whole patches")
        self.n_patches = self.target_times // patch_size
        self.backbone = EEGMamba(
            patch_size, d_model, d_model, n_layer, headdim, d_state, chunk_size
        )
        if checkpoint is not None:
            path = Path(checkpoint)
            if not path.is_file():
                raise FileNotFoundError(
                    f"EEGMamba checkpoint not found: {path}. "
                    "Run `uv run --locked python tools/cross_task/fetch_eegmamba_weights.py`."
                )
            state = torch.load(path, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=True)
        self.backbone.proj_out = nn.Identity()
        if frozen:
            self.backbone.requires_grad_(False)
        self.classifier = nn.Linear(d_model, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.target_times:
            x = F.interpolate(x, size=self.target_times, mode="linear", align_corners=False)
        batch, channels, _ = x.shape
        features = self.backbone(x.reshape(batch, channels, self.n_patches, self.patch_size))
        return self.classifier(features.mean(dim=(1, 2)))
