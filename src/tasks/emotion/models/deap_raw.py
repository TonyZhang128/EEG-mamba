"""LibEER journal TSception and ACRNN adaptations, commit dddff977 (MIT).

Copyright (c) 2024 xjtu-eeg. See src/third_party/LibEER.LICENSE.
"""

from __future__ import annotations

import torch
from braindecode.models.base import EEGModuleMixin
from torch import nn

from src.common.models.lstm import LSTMClassifier


class EEGLSTM(EEGModuleMixin, nn.Module):
    """Expose the repository's Conv-LSTM through Braindecode's raw EEG API."""

    def __init__(self, *, n_chans: int, n_outputs: int, n_times: int, sfreq: int, **kwargs):
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq)
        self.classifier = LSTMClassifier(n_channels=n_chans, n_classes=n_outputs, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class TSception(EEGModuleMixin, nn.Module):
    """Journal architecture with temporal, spatial and fusion stages."""

    def __init__(
        self,
        *,
        n_chans,
        n_outputs,
        n_times,
        sfreq,
        channel_names,
        temporal_filters=15,
        spatial_filters=15,
        hidden_size=32,
        dropout=0.5,
    ):
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq)
        left = [ch for ch in channel_names if ch[-1].isdigit() and int(ch[-1]) % 2]
        right = [ch[:-1] + str(int(ch[-1]) + 1) for ch in left]
        order = torch.tensor([channel_names.index(ch) for ch in left + right])
        self.register_buffer("channel_order", order)
        lateral_chans = len(order)
        self.temporal = nn.ModuleList(
            [
                self._conv(1, temporal_filters, (1, int(seconds * sfreq)), 8)
                for seconds in (0.5, 0.25, 0.125)
            ]
        )
        self.temporal_norm = nn.BatchNorm2d(temporal_filters)
        self.global_spatial = self._conv(temporal_filters, spatial_filters, (lateral_chans, 1), 2)
        self.hemispheres = self._conv(
            temporal_filters,
            spatial_filters,
            (lateral_chans // 2, 1),
            2,
            stride=(lateral_chans // 2, 1),
        )
        self.spatial_norm = nn.BatchNorm2d(spatial_filters)
        self.fusion = self._conv(spatial_filters, spatial_filters, (3, 1), 4)
        self.fusion_norm = nn.BatchNorm2d(spatial_filters)
        self.classifier = nn.Sequential(
            nn.Linear(spatial_filters, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_outputs),
        )

    @staticmethod
    def _conv(in_channels, out_channels, kernel, pool, stride=1):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel, stride=stride),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.index_select(1, self.channel_order).unsqueeze(1)
        x = self.temporal_norm(torch.cat([block(x) for block in self.temporal], dim=-1))
        x = self.spatial_norm(torch.cat([self.global_spatial(x), self.hemispheres(x)], dim=2))
        x = self.fusion_norm(self.fusion(x)).mean(dim=-1).squeeze(-1)
        return self.classifier(x)


class ACRNN(EEGModuleMixin, nn.Module):
    """Channel attention, convolution, LSTM and self-attention as in LibEER."""

    def __init__(
        self,
        *,
        n_chans,
        n_outputs,
        n_times,
        sfreq,
        attention_size=15,
        filters=40,
        hidden_size=64,
        num_layers=2,
        dropout=0.5,
    ):
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq)
        conv_width, pool_width, pool_stride = 45, 75, 10
        width = (n_times - conv_width + 1 - pool_width) // pool_stride + 1
        if width < 1:
            raise ValueError("ACRNN requires at least 119 time points")
        self.channel_attention = nn.Sequential(
            nn.Linear(n_chans, attention_size),
            nn.Tanh(),
            nn.Linear(attention_size, n_chans),
            nn.Softmax(dim=-1),
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(1, filters, (n_chans, conv_width)),
            nn.ELU(),
            nn.MaxPool2d((1, pool_width), stride=(1, pool_stride)),
            nn.Dropout2d(dropout),
        )
        self.lstm = nn.LSTM(filters * width, hidden_size, num_layers, batch_first=True)
        self.attention_query = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.attention_key = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.key = nn.Linear(hidden_size, hidden_size)
        self.attention = nn.Sequential(nn.ELU(), nn.Linear(hidden_size, hidden_size))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.channel_attention(x.mean(dim=-1)).unsqueeze(-1)
        features = self.cnn((x * weights).unsqueeze(1)).flatten(1).unsqueeze(1)
        _, (hidden, _) = self.lstm(features)
        last = hidden[-1]
        scores = self.attention(last @ self.attention_query + self.key(last) @ self.attention_key)
        weighted = (scores * last).softmax(dim=-1) * last
        return self.classifier(self.dropout(self.dropout(weighted)))
