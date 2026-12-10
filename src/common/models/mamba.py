"""Mamba 基线（M-002）：纯 PyTorch 选择性 SSM。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from src.common.modules.selective_scan import selective_scan


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class MambaBlock(nn.Module):
    """Pre-norm 残差 Mamba block。

    Input/output: (B, T, d_model)
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        chunk_size: int = 32,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.chunk_size = chunk_size

        self.norm = RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # A = -exp(A_log)，初始化为 -1, -2, ..., -d_state
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1))
        )
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # 官方 Mamba 的 dt bias 初始化
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # (B, T, d_inner)

        length = x.shape[1]
        x = self.conv1d(x.transpose(1, 2))[..., :length]  # causal conv
        x = F.silu(x)

        x_dbl = self.x_proj(x.transpose(1, 2))  # (B, T, dt_rank + 2*d_state)
        dt, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).transpose(1, 2).contiguous()  # (B, d_inner, T)

        y = selective_scan(
            x,
            dt,
            -torch.exp(self.A_log),
            B_ssm.transpose(1, 2),
            C_ssm.transpose(1, 2),
            self.D,
            chunk_size=self.chunk_size,
        )  # (B, d_inner, T)
        y = y.transpose(1, 2) * F.silu(z)
        return residual + self.out_proj(y)


class MambaClassifier(nn.Module):
    """Conv 前端 + N 个 Mamba block + mean/max pooling。

    Input:  (B, n_channels, T)
    Output: (B, n_classes) logits
    """

    def __init__(
        self,
        n_channels: int = 32,
        d_model: int = 64,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dropout: float = 0.3,
        n_classes: int = 2,
        conv_kernel: int = 16,
        conv_stride: int = 8,
        chunk_size: int = 32,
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
        self.blocks = nn.ModuleList(
            [
                MambaBlock(
                    d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    dt_rank=dt_rank,
                    chunk_size=chunk_size,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x).transpose(1, 2)  # (B, T', d_model)
        x = self.norm(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1)
        return self.head(pooled)
