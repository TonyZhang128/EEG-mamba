"""Shared building blocks for Chunk-Mamba and flat per-channel Mamba."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def normalize_eeg_input(
    x: torch.Tensor,
    *,
    input_clip: float,
) -> torch.Tensor:
    """Normalize each window and each channel independently."""
    compute_dtype = (
        torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    )
    normalized = x.to(compute_dtype)
    mean = normalized.mean(dim=-1, keepdim=True)
    variance = normalized.var(dim=-1, unbiased=False, keepdim=True)
    normalized = (normalized - mean) * torch.rsqrt(variance + 1e-5)
    normalized = normalized.clamp(-input_clip, input_clip)
    return normalized.to(dtype=x.dtype)


class TemporalAttentionPool(nn.Module):
    """Content-adaptive softmax pooling over a time axis.

    The input has the last dimension ``feature_dim`` and a time axis
    immediately before it. Optional ``mask`` has shape ``[..., time]`` and
    marks valid positions. The pooled output has the time axis removed.
    """

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.token_weight = nn.Parameter(torch.randn(feature_dim) * 0.02)

    def forward(
        self,
        x: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim < 2:
            raise ValueError(
                "TemporalAttentionPool expects at least (..., time, feature_dim), "
                f"got {tuple(x.shape)}"
            )
        if x.size(-1) != self.token_weight.numel():
            raise ValueError(
                f"expected feature_dim={self.token_weight.numel()}, "
                f"got {x.size(-1)}"
            )
        scores = torch.matmul(x, self.token_weight)  # (..., time)
        if mask is not None:
            if mask.shape != scores.shape:
                raise ValueError(
                    f"expected mask shape {tuple(scores.shape)}, "
                    f"got {tuple(mask.shape)}"
                )
            if not mask.any(dim=-1).all():
                raise ValueError("every attention row must have at least one valid token")
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.sum(weights.unsqueeze(-1) * x, dim=-2)
        return pooled, weights


class PatchEmbedding(nn.Module):
    """Per-channel CNN tokenizer: ``[B, C, T] -> [B, C, N, d_model]``."""

    def __init__(
        self,
        d_model: int,
        patch_length: int,
        patch_stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.proj = nn.Conv1d(
            1,
            d_model,
            kernel_size=patch_length,
            stride=patch_stride,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"PatchEmbedding expects (B, C, T), got {tuple(x.shape)}")
        batch, channels, time = x.shape
        if time < 1:
            raise ValueError("input must contain at least one time sample")

        num_tokens = (time + self.patch_stride - 1) // self.patch_stride
        required_length = self.patch_length + (num_tokens - 1) * self.patch_stride
        pad = max(0, required_length - time)

        # Conv1d expects (batch, input_channels, time); one input channel per EEG lead.
        flat = x.reshape(batch * channels, 1, time)
        if pad:
            flat = F.pad(flat, (0, pad), mode="replicate")
        tokens = self.proj(flat).transpose(1, 2)
        tokens = tokens.reshape(batch, channels, num_tokens, -1)
        return self.dropout(tokens)


class ChannelAttentionPool(nn.Module):
    """Apply content-adaptive softmax weights over channels."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.channel_weight = nn.Parameter(torch.randn(feature_dim) * 0.02)

    def forward(
        self,
        channel_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # channel_features: (batch, channels, feature_dim)
        scores = torch.matmul(channel_features, self.channel_weight)  # (B, C)
        weights = torch.softmax(scores, dim=-1)
        pooled = (weights.unsqueeze(-1) * channel_features).sum(dim=1)
        return pooled, weights


def build_classifier(
    feature_dim: int,
    hidden_dim: int,
    num_classes: int,
    dropout: float,
) -> nn.Sequential:
    """Shared MLP classification head."""
    return nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(feature_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_classes),
    )
