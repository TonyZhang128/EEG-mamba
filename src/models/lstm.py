"""LSTM 基线（M-001）。"""

from __future__ import annotations

import torch
from torch import nn


class LSTMClassifier(nn.Module):
    """Conv 前端 + 2 层单向 LSTM + mean/max pooling。

    Input:  (B, n_channels, T)
    Output: (B, n_classes) logits
    """

    def __init__(
        self,
        n_channels: int = 32,
        d_model: int = 96,
        hidden_size: int = 96,
        num_layers: int = 2,
        dropout: float = 0.3,
        n_classes: int = 2,
        conv_kernel: int = 16,
        conv_stride: int = 8,
    ) -> None:
        super().__init__()
        conv_padding = conv_kernel // 2 - 1
        self.frontend = nn.Sequential(
            nn.Conv1d(
                n_channels,
                d_model,
                kernel_size=conv_kernel,
                stride=conv_stride,
                padding=conv_padding,
            ),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.norm = nn.LayerNorm(d_model)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)  # (B, d_model, T')
        x = self.norm(x.transpose(1, 2))  # (B, T', d_model)
        x, _ = self.lstm(x)  # (B, T', hidden)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1)
        return self.head(pooled)
