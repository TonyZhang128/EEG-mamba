"""Dynamic spatial-guided hierarchical Chunk-Mamba."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .common import (
    ChannelAttentionPool,
    PatchEmbedding,
    TemporalAttentionPool,
    build_classifier,
    normalize_eeg_input,
)
from .mamba import GlobalMambaBlock, LocalMambaBlock


@dataclass(frozen=True)
class ChunkMambaConfig:
    """Configuration for :class:`ChunkMamba`.

    Args:
        num_channels: Number of EEG channels ``C``.
        d_model: Hidden feature width ``d``.
        patch_length: Number of raw EEG samples in one patch.
        patch_stride: Stride of the CNN patch tokenizer.
        chunk_size: Number of patches ``L`` per chunk.
        num_classes: Number of output classes.
        d_state: SSM state size ``N``.
        d_conv: Causal depthwise convolution kernel size.
        expand: Expansion ratio of the Mamba inner width.
        dt_rank: Low-rank timestep width; ``None`` uses ``ceil(d_model / 16)``.
        adjacency_dim: Query/key width ``d_a`` for dynamic adjacency.
        delta_groups: Number of shared groups in the multiplicative Delta factors.
        normalize_input: Apply per-window, per-channel z-score before CNN coding.
        input_clip: Symmetric clipping bound after input normalization.
        dropout: Dropout in the patch embedding and classifier.
        classifier_hidden_dim: Hidden width of the classifier MLP.
        use_parallel_scan: Use the differentiable parallel scan; ``False`` is
            intended only for reference and numerical tests.
        architecture: ``"chunked"`` for hierarchical Chunk-Mamba or
            ``"flat_channel_mamba"`` for per-channel Mamba over all patches.
        temporal_pooling: Time pooling for ``"flat_channel_mamba"``: ``"mean"``
            is ordinary arithmetic mean pooling and ``"attention"`` uses
            content-adaptive softmax attention over patches. The chunked
            architecture always uses attention pooling and ignores this value.
    """

    num_channels: int
    d_model: int = 32
    patch_length: int = 32
    patch_stride: int = 32
    chunk_size: int = 4
    num_classes: int = 2
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int | None = None
    adjacency_dim: int = 32
    delta_groups: int = 8
    normalize_input: bool = True
    input_clip: float = 8.0
    dropout: float = 0.1
    classifier_hidden_dim: int = 64
    use_parallel_scan: bool = True
    architecture: str = "chunked"
    temporal_pooling: str = "mean"

    def __post_init__(self) -> None:
        positive_ints = {
            "num_channels": self.num_channels,
            "d_model": self.d_model,
            "patch_length": self.patch_length,
            "patch_stride": self.patch_stride,
            "chunk_size": self.chunk_size,
            "num_classes": self.num_classes,
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand": self.expand,
            "adjacency_dim": self.adjacency_dim,
            "delta_groups": self.delta_groups,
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
        if self.architecture not in ("chunked", "flat_channel_mamba"):
            raise ValueError(
                "architecture must be 'chunked' or 'flat_channel_mamba', "
                f"got {self.architecture!r}"
            )
        if self.temporal_pooling not in ("mean", "attention"):
            raise ValueError(
                "temporal_pooling must be 'mean' or 'attention', "
                f"got {self.temporal_pooling!r}"
            )
        if self.architecture == "chunked":
            d_inner = self.expand * self.d_model
            if d_inner % self.delta_groups:
                raise ValueError(
                    f"global d_inner={d_inner} must be divisible by "
                    f"delta_groups={self.delta_groups}"
                )


@dataclass
class ChunkMambaAux:
    """Intermediate tensors returned when ``return_aux=True``."""

    adjacency: torch.Tensor
    delta: torch.Tensor
    temporal_delta_factor: torch.Tensor
    spatial_delta_factor: torch.Tensor
    chunk_representation: torch.Tensor
    channel_representation: torch.Tensor
    channel_attention_weights: torch.Tensor
    classifier_embedding: torch.Tensor
    local_patch_attention_weights: torch.Tensor
    global_chunk_attention_weights: torch.Tensor


@dataclass
class ChannelMambaAux:
    """Intermediate tensors for the flat per-channel Mamba baseline."""

    channel_representation: torch.Tensor
    channel_attention_weights: torch.Tensor
    classifier_embedding: torch.Tensor
    temporal_attention_weights: torch.Tensor | None = None


@dataclass
class _DeltaModulation:
    delta: torch.Tensor
    adjacency: torch.Tensor
    temporal_factor: torch.Tensor
    spatial_factor: torch.Tensor


class MultiplicativeDeltaModulator(nn.Module):
    """Generate adjacency and multiply the temporal/spatial timestep factors."""

    def __init__(
        self,
        num_channels: int,
        chunk_feature_dim: int,
        delta_dim: int,
        adjacency_dim: int,
        num_groups: int,
    ) -> None:
        super().__init__()
        if delta_dim % num_groups:
            raise ValueError(
                f"delta_dim={delta_dim} must be divisible by num_groups={num_groups}"
            )
        self.num_channels = num_channels
        self.adjacency_dim = adjacency_dim
        self.delta_dim = delta_dim
        self.num_groups = num_groups
        self.group_size = delta_dim // num_groups
        self.adjacency_scale = adjacency_dim**-0.5
        self.query = nn.Linear(chunk_feature_dim, adjacency_dim, bias=False)
        self.key = nn.Linear(chunk_feature_dim, adjacency_dim, bias=False)
        self.temporal_factor = nn.Linear(chunk_feature_dim, num_groups)
        self.spatial_factor = nn.Linear(num_channels, num_groups)

    def forward(self, features: torch.Tensor) -> _DeltaModulation:
        # features: (batch, chunks, channels, chunk_feature_dim)
        query = self.query(features)
        key = self.key(features)
        logits = torch.matmul(query, key.transpose(-1, -2)) * self.adjacency_scale
        adjacency = torch.softmax(logits, dim=-1)

        temporal = F.softplus(self.temporal_factor(features))
        spatial = F.softplus(self.spatial_factor(adjacency))
        delta = (temporal * spatial).repeat_interleave(self.group_size, dim=-1)
        return _DeltaModulation(
            delta=delta,
            adjacency=adjacency,
            temporal_factor=temporal,
            spatial_factor=spatial,
        )


class ChunkMamba(nn.Module):
    """Dynamic Spatial-Guided Hierarchical Chunk-Mamba classifier.

    Input shape is ``(B, C, T)`` and output shape is ``(B, num_classes)``.
    """

    def __init__(self, config: ChunkMambaConfig | None = None, **kwargs) -> None:
        super().__init__()
        if config is not None and kwargs:
            raise TypeError("pass either config or keyword arguments, not both")
        self.config = config if config is not None else ChunkMambaConfig(**kwargs)
        cfg = self.config
        self.chunk_feature_dim = cfg.d_model
        self.d_inner = cfg.expand * self.chunk_feature_dim

        self.patch_embedding = PatchEmbedding(
            cfg.d_model,
            cfg.patch_length,
            cfg.patch_stride,
            cfg.dropout,
        )
        if cfg.architecture == "chunked":
            self.local_mamba = LocalMambaBlock(
                cfg.d_model,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                expand=cfg.expand,
                dt_rank=cfg.dt_rank,
                use_parallel_scan=cfg.use_parallel_scan,
            )
            self.local_patch_pool = TemporalAttentionPool(cfg.d_model)
            self.delta_modulator = MultiplicativeDeltaModulator(
                cfg.num_channels,
                self.chunk_feature_dim,
                self.d_inner,
                cfg.adjacency_dim,
                cfg.delta_groups,
            )
            self.global_mamba = GlobalMambaBlock(
                self.chunk_feature_dim,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                expand=cfg.expand,
                use_parallel_scan=cfg.use_parallel_scan,
            )
            self.global_chunk_pool = TemporalAttentionPool(cfg.d_model)
        else:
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
        self.channel_pool = ChannelAttentionPool(self.chunk_feature_dim)
        self.final_norm = nn.LayerNorm(self.chunk_feature_dim)
        self.classifier = build_classifier(
            self.chunk_feature_dim,
            cfg.classifier_hidden_dim,
            cfg.num_classes,
            cfg.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ChunkMambaAux | ChannelMambaAux]:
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

        # Stage 1: input normalization, CNN patch embedding and chunk partition.
        embedded = self.patch_embedding(x)  # (B, C, N, d)
        if cfg.architecture == "flat_channel_mamba":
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
            return logits, ChannelMambaAux(
                channel_representation=channel_representation,
                channel_attention_weights=channel_weights,
                classifier_embedding=classifier_embedding,
                temporal_attention_weights=temporal_weights,
            )

        patches = embedded.size(2)
        remainder = patches % cfg.chunk_size
        valid_last = cfg.chunk_size if remainder == 0 else remainder
        chunks = (patches + cfg.chunk_size - 1) // cfg.chunk_size
        if remainder:
            embedded = F.pad(embedded, (0, 0, 0, cfg.chunk_size - remainder))
        embedded = embedded.reshape(
            batch, channels, chunks, cfg.chunk_size, cfg.d_model
        ).permute(0, 2, 1, 3, 4)

        # Stage 2: independent local Mamba and patch-level attention pooling.
        local = self.local_mamba(embedded)
        valid_lengths = torch.full(
            (chunks,),
            cfg.chunk_size,
            dtype=torch.long,
            device=local.device,
        )
        valid_lengths[-1] = valid_last
        positions = torch.arange(cfg.chunk_size, device=local.device)
        patch_mask = positions.unsqueeze(0) < valid_lengths.unsqueeze(1)
        patch_mask = patch_mask.view(1, chunks, 1, cfg.chunk_size).expand(
            batch, chunks, channels, cfg.chunk_size
        )
        chunk_representation, local_weights = self.local_patch_pool(
            local,
            mask=patch_mask,
        )  # (B, K, C, d), (B, K, C, L)

        # Stage 3/4a: projected adjacency and multiplicative Delta factors.
        modulation = self.delta_modulator(chunk_representation)
        delta = modulation.delta
        adjacency = modulation.adjacency

        # Stage 4b: channel-wise global scan over K chunks.
        sequence_u = chunk_representation.permute(0, 2, 1, 3).reshape(
            batch * channels, chunks, self.chunk_feature_dim
        )
        sequence_delta = delta.permute(0, 2, 1, 3).reshape(
            batch * channels, chunks, self.d_inner
        )
        global_sequence = self.global_mamba(sequence_u, sequence_delta)
        global_output = global_sequence.reshape(
            batch, channels, chunks, self.chunk_feature_dim
        )
        global_output = global_output.permute(0, 2, 1, 3)  # (B, K, C, F)

        # Stage 5: per-channel chunk attention -> channel attention -> classifier.
        channel_representation, global_weights = self.global_chunk_pool(
            global_output.permute(0, 2, 1, 3)
        )  # (B, C, F), (B, C, K)
        pooled, channel_weights = self.channel_pool(
            channel_representation
        )  # (B, F), (B, C)
        classifier_embedding = self.final_norm(pooled)
        logits = self.classifier(classifier_embedding)

        if not return_aux:
            return logits
        return logits, ChunkMambaAux(
            adjacency=adjacency,
            delta=delta,
            temporal_delta_factor=modulation.temporal_factor,
            spatial_delta_factor=modulation.spatial_factor,
            chunk_representation=chunk_representation,
            channel_representation=channel_representation,
            channel_attention_weights=channel_weights,
            classifier_embedding=classifier_embedding,
            local_patch_attention_weights=local_weights,
            global_chunk_attention_weights=global_weights,
        )
