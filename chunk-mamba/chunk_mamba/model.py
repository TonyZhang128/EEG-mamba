"""Dynamic spatial-guided hierarchical Chunk-Mamba."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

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
        temporal_kernel: Kernel size of the causal temporal CNN.
        temporal_stride: Temporal downsampling stride ``s``.
        dropout: Dropout in the patch embedding and classifier.
        classifier_hidden_dim: Hidden width of the classifier MLP.
        use_parallel_scan: Use the differentiable parallel scan; ``False`` is
            intended only for reference and numerical tests.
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
    temporal_kernel: int = 4
    temporal_stride: int = 2
    dropout: float = 0.1
    classifier_hidden_dim: int = 64
    use_parallel_scan: bool = True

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
            "temporal_kernel": self.temporal_kernel,
            "temporal_stride": self.temporal_stride,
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


@dataclass
class ChunkMambaAux:
    """Intermediate tensors returned when ``return_aux=True``."""

    adjacency: torch.Tensor
    delta: torch.Tensor
    temporal_delta_factor: torch.Tensor
    spatial_delta_factor: torch.Tensor
    chunk_representation: torch.Tensor
    channel_representation: torch.Tensor


@dataclass
class _DeltaModulation:
    delta: torch.Tensor
    adjacency: torch.Tensor
    temporal_factor: torch.Tensor
    spatial_factor: torch.Tensor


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


class CausalTemporalCNN(nn.Module):
    """Causal depthwise downsampler with output ``ceil(L / stride)``."""

    def __init__(self, d_model: int, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.depthwise = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            stride=stride,
            groups=d_model,
            bias=True,
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 3:
            raise ValueError("CausalTemporalCNN expects (..., length, channels)")
        leading = x.shape[:-2]
        length, dim = x.shape[-2:]
        flat = x.reshape(-1, length, dim).transpose(1, 2)
        left_padding = self.kernel_size - 1
        if left_padding:
            flat = F.pad(flat, (left_padding, 0))
        flat = self.activation(self.depthwise(flat))
        out_len = (length + self.stride - 1) // self.stride
        flat = flat[..., :out_len]
        return flat.transpose(1, 2).reshape(*leading, out_len, dim)


class MultiplicativeDeltaModulator(nn.Module):
    """Generate adjacency and multiply the temporal/spatial timestep factors."""

    def __init__(
        self,
        num_channels: int,
        chunk_feature_dim: int,
        delta_dim: int,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.adjacency_scale = chunk_feature_dim**-0.5
        self.temporal_factor = nn.Linear(chunk_feature_dim, delta_dim)
        self.spatial_factor = nn.Linear(num_channels, delta_dim)

    def forward(self, features: torch.Tensor) -> _DeltaModulation:
        # features: (batch, chunks, channels, chunk_feature_dim)
        logits = torch.matmul(features, features.transpose(-1, -2)) * self.adjacency_scale
        adjacency = torch.softmax(logits, dim=-1)

        temporal = F.softplus(self.temporal_factor(features))
        spatial = F.softplus(self.spatial_factor(adjacency))
        delta = temporal * spatial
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
        self.downsampled_length = (
            cfg.chunk_size + cfg.temporal_stride - 1
        ) // cfg.temporal_stride
        self.chunk_feature_dim = self.downsampled_length * cfg.d_model
        self.d_inner = cfg.expand * self.chunk_feature_dim

        self.patch_embedding = PatchEmbedding(
            cfg.d_model,
            cfg.patch_length,
            cfg.patch_stride,
            cfg.dropout,
        )
        self.local_mamba = LocalMambaBlock(
            cfg.d_model,
            d_state=cfg.d_state,
            d_conv=cfg.d_conv,
            expand=cfg.expand,
            dt_rank=cfg.dt_rank,
            use_parallel_scan=cfg.use_parallel_scan,
        )
        self.temporal_cnn = CausalTemporalCNN(
            cfg.d_model, cfg.temporal_kernel, cfg.temporal_stride
        )
        self.delta_modulator = MultiplicativeDeltaModulator(
            cfg.num_channels,
            self.chunk_feature_dim,
            self.d_inner,
        )
        self.global_mamba = GlobalMambaBlock(
            self.chunk_feature_dim,
            d_state=cfg.d_state,
            d_conv=cfg.d_conv,
            expand=cfg.expand,
            use_parallel_scan=cfg.use_parallel_scan,
        )
        self.final_norm = nn.LayerNorm(self.chunk_feature_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(self.chunk_feature_dim, cfg.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.classifier_hidden_dim, cfg.num_classes),
        )

    def _concatenate_chunk_tokens(
        self,
        z: torch.Tensor,
        *,
        valid_last_length: int,
    ) -> torch.Tensor:
        """Zero invalid tail positions, then concatenate all remaining tokens."""
        batch, chunks, channels, down_length, dim = z.shape
        cfg = self.config
        valid_lengths = torch.full(
            (chunks,),
            cfg.chunk_size,
            dtype=torch.long,
            device=z.device,
        )
        valid_lengths[-1] = valid_last_length
        valid_down = (valid_lengths + cfg.temporal_stride - 1) // cfg.temporal_stride
        positions = torch.arange(down_length, device=z.device)
        mask = positions.unsqueeze(0) < valid_down.unsqueeze(1)
        mask = mask.to(dtype=z.dtype).view(1, chunks, 1, down_length, 1)
        z = z * mask
        return z.reshape(batch, chunks, channels, down_length * dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ChunkMambaAux]:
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

        # Stage 1: CNN patch embedding and chunk partition.
        embedded = self.patch_embedding(x)  # (B, C, N, d)
        patches = embedded.size(2)
        remainder = patches % cfg.chunk_size
        valid_last = cfg.chunk_size if remainder == 0 else remainder
        chunks = (patches + cfg.chunk_size - 1) // cfg.chunk_size
        if remainder:
            embedded = F.pad(embedded, (0, 0, 0, cfg.chunk_size - remainder))
        embedded = embedded.reshape(
            batch, channels, chunks, cfg.chunk_size, cfg.d_model
        ).permute(0, 2, 1, 3, 4)

        # Stage 2: independent local Mamba, temporal CNN and token concatenation.
        local = self.local_mamba(embedded)
        downsampled = self.temporal_cnn(local)
        chunk_representation = self._concatenate_chunk_tokens(
            downsampled, valid_last_length=valid_last
        )  # (B, K, C, L' * d)

        # Stage 3/4a: projection-free adjacency and multiplicative Delta factors.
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

        # Stage 5: chunk pooling -> channel pooling -> classifier.
        channel_representation = global_output.mean(dim=1)  # (B, C, F)
        pooled = channel_representation.mean(dim=1)  # (B, L' * d)
        logits = self.classifier(self.final_norm(pooled))

        if not return_aux:
            return logits
        return logits, ChunkMambaAux(
            adjacency=adjacency,
            delta=delta,
            temporal_delta_factor=modulation.temporal_factor,
            spatial_delta_factor=modulation.spatial_factor,
            chunk_representation=chunk_representation,
            channel_representation=channel_representation,
        )
