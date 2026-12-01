"""LibEER DGCNN and CDCN adaptations, commit dddff977 (MIT).

Copyright (c) 2024 xjtu-eeg. See src/third_party/LibEER.LICENSE.
"""

from __future__ import annotations

import torch
from torch import nn


class ChebyshevConv(nn.Module):
    def __init__(self, n_features: int, width: int, order: int):
        super().__init__()
        self.order = order
        self.weight = nn.Parameter(torch.empty(order * n_features, width))
        nn.init.xavier_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor, laplacian: torch.Tensor) -> torch.Tensor:
        terms = [x]
        if self.order >= 2:
            terms.append(laplacian @ x)
        for _ in range(2, self.order):
            terms.append(2 * (laplacian @ terms[-1]) - terms[-2])
        return torch.stack(terms, dim=-1).flatten(-2) @ self.weight


class DGCNN(nn.Module):
    """Learn one electrode adjacency matrix from (batch, electrodes, bands)."""

    def __init__(
        self,
        *,
        n_chans,
        n_outputs,
        n_features,
        widths=(128,),
        order=2,
        dropout=0.5,
    ):
        super().__init__()
        if order < 1 or not widths:
            raise ValueError("DGCNN requires a positive graph order and at least one graph layer")
        self.adjacency = nn.Parameter(torch.empty(n_chans, n_chans))
        self.adj_bias = nn.Parameter(torch.empty(1))
        nn.init.xavier_uniform_(self.adjacency)
        nn.init.trunc_normal_(self.adj_bias, std=0.1)
        self.register_buffer("identity", torch.eye(n_chans), persistent=False)
        self.graph = nn.ModuleList(
            [
                ChebyshevConv(in_features, width, order)
                for in_features, width in zip([n_features, *widths[:-1]], widths)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(n_chans * widths[-1], 256), nn.Dropout(dropout), nn.Linear(256, n_outputs)
        )
        for layer in (self.classifier[0], self.classifier[2]):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adj = (self.adjacency + self.adj_bias).relu()
        inv_degree = (adj.sum(dim=1) + 1e-5).rsqrt()
        laplacian = self.identity - adj * inv_degree[:, None] * inv_degree[None, :]
        for convolution in self.graph:
            x = (self.dropout(convolution(x, laplacian)) + convolution.bias).relu()
        return self.classifier(self.dropout(x.flatten(1)))


class DenseLayer(nn.Module):
    def __init__(self, channels: int, growth: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, growth, (3, 1), padding=(1, 0), bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x, self.layers(x)), dim=1)


class CDCN(nn.Module):
    """Channel-fused DenseNet over (batch, electrodes, bands)."""

    def __init__(
        self,
        *,
        n_chans,
        n_outputs,
        n_features,
        growth_rate=12,
        block_layers=(6, 6, 6),
        dropout=0.5,
    ):
        super().__init__()
        if n_features < 5 or n_chans < 4 or len(block_layers) != 3:
            raise ValueError("CDCN requires at least 5 bands, 4 electrodes and 3 dense blocks")
        width = 2 * growth_rate
        layers = [nn.Conv2d(1, width, (1, 5), bias=False), nn.BatchNorm2d(width), nn.ReLU()]
        for block_no, depth in enumerate(block_layers):
            for _ in range(depth):
                layers.append(DenseLayer(width, growth_rate, dropout))
                width += growth_rate
            if block_no < 2:
                layers.extend([nn.BatchNorm2d(width), nn.ReLU(), nn.Conv2d(width, width, 1)])
                if block_no == 1:
                    layers.append(nn.ZeroPad2d((0, 0, 0, 1)))
                layers.append(nn.MaxPool2d((2, 1), stride=2))
        self.features = nn.Sequential(*layers, nn.BatchNorm2d(width), nn.ReLU())
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, n_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x.unsqueeze(1)).mean(dim=(2, 3)))
