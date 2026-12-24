"""Flat per-channel Mamba baseline without chunk summarization."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .common import (
    ChannelAttentionPool,
    PatchEmbedding,
    TemporalAttentionPool,
    build_classifier,
    normalize_eeg_input,
)
from .mamba import LocalMambaBlock


@dataclass
class FlatChannelMambaAux:
    """Intermediate tensors for the flat per-channel Mamba baseline."""

    channel_representation: torch.Tensor
    channel_attention_weights: torch.Tensor
    classifier_embedding: torch.Tensor
    temporal_attention_weights: torch.Tensor | None = None


# Backward-compatible alias for existing result/analysis code.
ChannelMambaAux = FlatChannelMambaAux


@dataclass(frozen=True)
class FlatChannelMambaConfig:
    """Configuration for :class:`FlatChannelMamba`."""

    num_channels: int
    d_model: int = 32
    patch_length: int = 32
    patch_stride: int = 32
    num_classes: int = 2
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int | None = None
    normalize_input: bool = True
    input_clip: float = 8.0
    dropout: float = 0.1
    classifier_hidden_dim: int = 64
    use_parallel_scan: bool = True
    temporal_pooling: str = "mean"

    def __post_init__(self) -> None:
        positive_ints = {
            "num_channels": self.num_channels,
            "d_model": self.d_model,
            "patch_length": self.patch_length,
            "patch_stride": self.patch_stride,
            "num_classes": self.num_classes,
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand": self.expand,
            "classifier_hidden_dim": self.classifier_hidden_dim,
        }
        for name, value in positive_ints.items():
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.dt_rank is not None and (
            not isinstance(self.dt_rank, int) or self.dt_rank < 1
        ):
            raise ValueError(f"dt_rank must be a positive integer or None, got {self.dt_rank!r}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if not isinstance(self.normalize_input, bool):
            raise TypeError(
                f"normalize_input must be a bool, got {self.normalize_input!r}"
            )
        if not isinstance(self.input_clip, (int, float)) or self.input_clip <= 0:
            raise ValueError(
                f"input_clip must be a positive number, got {self.input_clip!r}"
            )
        if self.temporal_pooling not in ("mean", "attention"):
            raise ValueError(
                "temporal_pooling must be 'mean' or 'attention', "
                f"got {self.temporal_pooling!r}"
            )


class FlatChannelMamba(nn.Module):
    """Per-channel Mamba over all patches, followed by time and channel pooling.

    Input shape is ``(B, C, T)`` and output shape is ``(B, num_classes)``.
    """

    def __init__(
        self,
        config: FlatChannelMambaConfig | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise TypeError("pass either config or keyword arguments, not both")
        self.config = (
            config if config is not None else FlatChannelMambaConfig(**kwargs)
        )
        cfg = self.config
        self.chunk_feature_dim = cfg.d_model

        self.patch_embedding = PatchEmbedding(
            cfg.d_model,
            cfg.patch_length,
            cfg.patch_stride,
            cfg.dropout,
        )
        self.channel_mamba = LocalMambaBlock(
            cfg.d_model,
            d_state=cfg.d_state,
            d_conv=cfg.d_conv,
            expand=cfg.expand,
            dt_rank=cfg.dt_rank,
            use_parallel_scan=cfg.use_parallel_scan,
        )
        if cfg.temporal_pooling == "attention":
            self.temporal_pool = TemporalAttentionPool(cfg.d_model)
        self.channel_pool = ChannelAttentionPool(cfg.d_model)
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.classifier = build_classifier(
            cfg.d_model,
            cfg.classifier_hidden_dim,
            cfg.num_classes,
            cfg.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, FlatChannelMambaAux]:
        cfg = self.config
        if x.ndim != 3:
            raise ValueError(f"expected input (B, C, T), got {tuple(x.shape)}")
        batch, channels, time = x.shape
        if channels != cfg.num_channels:
            raise ValueError(
                f"expected {cfg.num_channels} channels, got {channels}"
            )
        if time < 1:
            raise ValueError("input must contain at least one time sample")
        if cfg.normalize_input:
            x = normalize_eeg_input(x, input_clip=cfg.input_clip)

        embedded = self.patch_embedding(x)  # (B, C, N, d)
        channel_sequence = self.channel_mamba(embedded)  # (B, C, N, d)
        temporal_weights = None
        if cfg.temporal_pooling == "attention":
            channel_representation, temporal_weights = self.temporal_pool(
                channel_sequence
            )
        else:
            channel_representation = channel_sequence.mean(dim=2)
        pooled, channel_weights = self.channel_pool(channel_representation)
        classifier_embedding = self.final_norm(pooled)
        logits = self.classifier(classifier_embedding)
        if not return_aux:
            return logits
        return logits, FlatChannelMambaAux(
            channel_representation=channel_representation,
            channel_attention_weights=channel_weights,
            classifier_embedding=classifier_embedding,
            temporal_attention_weights=temporal_weights,
        )


# Backward-compatible alias for existing analysis code.
ChannelMamba = FlatChannelMamba
