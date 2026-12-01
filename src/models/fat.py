"""Fourier Adjacency Transformer (FAT), ported from YanhaoHuang23/FAT.

Reference: Wang et al., "A novel Fourier Adjacency Transformer for advanced EEG
emotion recognition", MICCAI 2025, https://github.com/YanhaoHuang23/FAT.
The port keeps the released architecture, including the FAN projection, the
learnable adjacency matrix and the two dynamic-graph weight branches. It only
adapts the input to the repository's ``(batch, channels, bands)`` convention.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class FANLayer(nn.Module):
    """Fourier analytic layer used by FAT for query/key/value projections."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        p_ratio: float = 0.25,
        activation: str | nn.Module = "gelu",
        use_p_bias: bool = True,
    ) -> None:
        super().__init__()
        if not 0 < p_ratio < 0.5:
            raise ValueError("p_ratio must be between 0 and 0.5")
        periodic = int(output_dim * p_ratio)
        aperiodic = output_dim - 2 * periodic
        self.input_linear_p = nn.Linear(input_dim, periodic, bias=use_p_bias)
        self.input_linear_g = nn.Linear(input_dim, aperiodic)
        self.activation = getattr(F, activation) if isinstance(activation, str) else activation
        nn.init.kaiming_uniform_(self.input_linear_p.weight, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.input_linear_g.weight, nonlinearity="relu")
        if self.input_linear_p.bias is not None:
            nn.init.zeros_(self.input_linear_p.bias)
        if self.input_linear_g.bias is not None:
            nn.init.zeros_(self.input_linear_g.bias)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        periodic = self.input_linear_p(src)
        aperiodic = self.activation(self.input_linear_g(src))
        return torch.cat((torch.cos(periodic), torch.sin(periodic), aperiodic), dim=-1)


def normalized_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    """ReLU threshold followed by symmetric degree normalization, as released."""
    adjacency = F.relu(adjacency)
    degree = adjacency.sum(dim=1)
    inverse = 1 / torch.sqrt(degree + 1e-10)
    return adjacency * inverse[:, None] * inverse[None, :]


class DynamicGraphLearner(nn.Module):
    def __init__(self, n_nodes: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.adjacency = nn.Parameter(torch.randn(n_nodes, n_nodes))
        nn.init.xavier_normal_(self.adjacency)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = normalized_adjacency(self.adjacency)
        return normalized[None, None].expand(x.shape[0], self.num_heads, -1, -1)


class FourierAdjacentAttention(nn.Module):
    """Multi-head attention whose heads are grouped around two dynamic graphs."""

    def __init__(self, emb_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if num_heads % 2 or emb_size % num_heads:
            raise ValueError("FAT requires an even number of heads dividing emb_size")
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads
        self.keys = FANLayer(emb_size, emb_size, activation=nn.Identity())
        self.queries = FANLayer(emb_size, emb_size, activation=nn.Identity())
        self.values = FANLayer(emb_size, emb_size, activation=nn.Identity())
        self.projection = nn.Linear(emb_size, emb_size)
        self.dg_weight_linear1 = nn.Linear(emb_size // 2, 1)
        self.dg_weight_linear2 = nn.Linear(emb_size // 2, 1)

    def _graph_weight(self, queries: torch.Tensor, half: int, linear: nn.Linear) -> torch.Tensor:
        # (B, half_heads, n, head_dim) -> (B, n, emb_size / 2)
        batch, _, length, _ = queries.shape
        weight = linear(queries.permute(0, 2, 1, 3).reshape(batch, length, -1))
        return weight.sigmoid().unsqueeze(1).expand(-1, half, -1, length)

    def forward(
        self,
        x: torch.Tensor,
        dynamic_graph1: torch.Tensor | None = None,
        dynamic_graph2: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        head = self.num_heads
        dim = self.head_dim
        queries = self.queries(x).reshape(batch, length, head, dim).permute(0, 2, 1, 3)
        keys = self.keys(x).reshape(batch, length, head, dim).permute(0, 2, 1, 3)
        values = self.values(x).reshape(batch, length, head, dim).permute(0, 2, 1, 3)
        energy = torch.einsum("bhqd,bhkd->bhqk", queries, keys)
        half = head // 2
        if dynamic_graph1 is not None:
            energy[:, :half] = energy[:, :half] + self._graph_weight(
                queries[:, :half], half, self.dg_weight_linear1
            ) * dynamic_graph1
        if dynamic_graph2 is not None:
            energy[:, half:] = energy[:, half:] + self._graph_weight(
                queries[:, half:], half, self.dg_weight_linear2
            ) * dynamic_graph2
        attention = (energy / self.emb_size**0.5).softmax(dim=-1)
        out = torch.einsum("bhqk,bhkd->bhqd", attention, values)
        return self.projection(out.permute(0, 2, 1, 3).reshape(batch, length, -1))


class FAT(nn.Module):
    """Fourier Adjacency Transformer for band-feature EEG classification."""

    def __init__(
        self,
        *,
        n_chans: int,
        n_features: int,
        n_outputs: int,
        emb_size: int = 40,
        depth: int = 6,
        num_heads: int = 8,
        dropout: float = 0.2,
        head_dropout: float = 0.3,
        use_dynamic_graph: bool = True,
    ) -> None:
        super().__init__()
        self.patch_embedding = nn.Sequential(
            nn.Conv2d(n_features, emb_size // 2, kernel_size=(1, 1)),
            nn.BatchNorm2d(emb_size // 2),
            nn.ReLU(),
            nn.Conv2d(emb_size // 2, emb_size, kernel_size=(1, 1)),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
        )
        # Parameter follows the released code: [1, 1, channels, bands].
        self.position_encodings = nn.Parameter(torch.randn(1, 1, n_chans, n_features))
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        self.encoder = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attention": nn.ModuleDict(
                            {
                                "norm": nn.LayerNorm(emb_size),
                                "faa": FourierAdjacentAttention(emb_size, num_heads, dropout),
                            }
                        ),
                        "feed_forward": nn.Sequential(
                            nn.LayerNorm(emb_size),
                            nn.Linear(emb_size, 4 * emb_size),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(4 * emb_size, emb_size),
                            nn.Dropout(dropout),
                        ),
                        "dropout": nn.Dropout(dropout),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.position_dropout = nn.Dropout(0.1)
        self.head_norm = nn.LayerNorm(emb_size)
        self.classifier = nn.Linear(emb_size, n_outputs)
        self.use_dynamic_graph = use_dynamic_graph
        if use_dynamic_graph:
            self.graph1 = DynamicGraphLearner(n_chans + 1, num_heads // 2)
            self.graph2 = DynamicGraphLearner(n_chans + 1, num_heads // 2)
        self.register_buffer(
            "position",
            self._positional_encoding(n_chans + 1, emb_size),
            persistent=True,
        )

    @staticmethod
    def _positional_encoding(length: int, emb_size: int) -> torch.Tensor:
        position = torch.arange(length, dtype=torch.float).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, emb_size, 2).float() * (-torch.log(torch.tensor(10000.0)) / emb_size)
        )
        encoding = torch.zeros(length, emb_size)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        return encoding.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("FAT expects (batch, channels, bands)")
        x = x.unsqueeze(1) + self.position_encodings
        x = x.squeeze(1).permute(0, 2, 1).unsqueeze(-1)
        x = self.patch_embedding(x).squeeze(-1).permute(0, 2, 1)
        tokens = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        tokens = self.position_dropout(tokens + self.position[:, : tokens.shape[1]])
        graph1 = self.graph1(tokens) if self.use_dynamic_graph else None
        graph2 = self.graph2(tokens) if self.use_dynamic_graph else None
        for block in self.encoder:
            tokens = tokens + block["dropout"](
                block["attention"]["faa"](block["attention"]["norm"](tokens), graph1, graph2)
            )
            tokens = tokens + block["feed_forward"](tokens)
        return self.classifier(self.head_norm(tokens[:, 0]))
