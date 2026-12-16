"""Mamba selective state-space blocks backed by the parallel scan.

The local block follows the original Mamba mixer: input projection, causal
depthwise convolution, selective ``dt/B/C`` projection, parallel scan, static
``D`` skip and gated output.  The global block keeps the same state-space
mechanics but accepts an externally modulated ``dt`` so spatial guidance can be
inserted without replacing ``A/B/C/D`` or the input-dependent state-space path.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from .pscan import pscan


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def _sequential_scan(delta_a: torch.Tensor, delta_b_x: torch.Tensor) -> torch.Tensor:
    """Reference recurrence for tests and numerical fallback."""
    hidden = delta_a.new_zeros(
        delta_a.size(0), delta_a.size(2), delta_a.size(3)
    )
    states: list[torch.Tensor] = []
    for step in range(delta_a.size(1)):
        hidden = delta_a[:, step] * hidden + delta_b_x[:, step]
        states.append(hidden)
    return torch.stack(states, dim=1)


def selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor | None = None,
    *,
    use_parallel_scan: bool = True,
) -> torch.Tensor:
    """Selective scan with ``x, dt: (B, L, d_inner)`` and ``b, c: (B, L, d_state)``.

    ``a`` has shape ``(d_inner, d_state)`` and contains the negative state
    diagonal.  The returned tensor has shape ``(B, L, d_inner)``.
    """
    if x.ndim != 3 or x.shape != dt.shape:
        raise ValueError(f"x/dt must be matching (B, L, D) tensors, got {x.shape}, {dt.shape}")
    batch, length, dim = x.shape
    state = a.size(1)
    expected_bc = (batch, length, state)
    if a.shape[0] != dim or b.shape != expected_bc or c.shape != expected_bc:
        raise ValueError(
            f"expected a ({dim}, N) and b/c {expected_bc}, got {a.shape}, {b.shape}, {c.shape}"
        )
    if d is not None and d.shape != (dim,):
        raise ValueError(f"expected d ({dim},), got {d.shape}")

    compute_dtype = (
        torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    )
    x_compute = x.to(compute_dtype)
    dt_compute = dt.to(compute_dtype)
    a_compute = a.to(compute_dtype)
    b_compute = b.to(compute_dtype)
    c_compute = c.to(compute_dtype)

    delta_a = torch.exp(dt_compute.unsqueeze(-1) * a_compute.unsqueeze(0).unsqueeze(0))
    delta_b_x = (
        dt_compute.unsqueeze(-1)
        * x_compute.unsqueeze(-1)
        * b_compute.unsqueeze(2)
    )

    scan: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = (
        pscan if use_parallel_scan else _sequential_scan
    )
    states = scan(delta_a, delta_b_x)
    y = (states * c_compute.unsqueeze(2)).sum(dim=-1)
    if d is not None:
        y = y + x_compute * d.to(compute_dtype).unsqueeze(0).unsqueeze(0)
    return y.to(x.dtype)


def _initialize_a_log(d_inner: int, d_state: int) -> nn.Parameter:
    a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
    return nn.Parameter(torch.log(a))


class LocalMambaBlock(nn.Module):
    """Pre-norm residual Mamba block for independent sequences."""

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        use_parallel_scan: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank
        self.use_parallel_scan = use_parallel_scan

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
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        nn.init.uniform_(
            self.dt_proj.weight,
            -(self.dt_rank**-0.5),
            self.dt_rank**-0.5,
        )
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        self.A_log = _initialize_a_log(self.d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("LocalMambaBlock expects at least (..., length, channels)")
        leading = x.shape[:-2]
        length, dim = x.shape[-2:]
        if dim != self.d_model:
            raise ValueError(f"expected channel size {self.d_model}, got {dim}")
        flat = x.reshape(-1, length, dim)
        residual = flat
        normalized = self.norm(flat)
        x_branch, z_branch = self.in_proj(normalized).chunk(2, dim=-1)

        conv = self.conv1d(x_branch.transpose(1, 2))[..., :length]
        x_branch = F.silu(conv.transpose(1, 2))

        dt_bc = self.x_proj(x_branch)
        dt, b, c = torch.split(
            dt_bc, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt))
        a = -torch.exp(self.A_log.float())
        y = selective_scan(
            x_branch,
            dt,
            a,
            b,
            c,
            self.D,
            use_parallel_scan=self.use_parallel_scan,
        )
        y = y * F.silu(z_branch)
        out = residual + self.out_proj(y)
        return out.reshape(*leading, length, dim)


class GlobalMambaBlock(nn.Module):
    """Channel-wise global Mamba block with an externally supplied ``dt``.

    ``A_log``, ``B``, ``C``, ``D``, causal convolution and the gated output path
    remain Mamba operations.  Only the timestep projection is supplied by the
    spatial-guidance module.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        use_parallel_scan: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.use_parallel_scan = use_parallel_scan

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
        self.bc_proj = nn.Linear(self.d_inner, 2 * d_state, bias=False)
        self.A_log = _initialize_a_log(self.d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("GlobalMambaBlock expects (batch, length, channels)")
        batch, length, dim = x.shape
        if dim != self.d_model:
            raise ValueError(f"expected channel size {self.d_model}, got {dim}")
        if dt.shape != (batch, length, self.d_inner):
            raise ValueError(
                f"expected dt {(batch, length, self.d_inner)}, got {tuple(dt.shape)}"
            )

        residual = x
        x_branch, z_branch = self.in_proj(self.norm(x)).chunk(2, dim=-1)
        conv = self.conv1d(x_branch.transpose(1, 2))[..., :length]
        x_branch = F.silu(conv.transpose(1, 2))
        b, c = self.bc_proj(x_branch).chunk(2, dim=-1)
        a = -torch.exp(self.A_log.float())
        y = selective_scan(
            x_branch,
            dt,
            a,
            b,
            c,
            self.D,
            use_parallel_scan=self.use_parallel_scan,
        )
        y = y * F.silu(z_branch)
        return residual + self.out_proj(y)
