"""纯 PyTorch 的分块选择性扫描（selective scan）。

复现 Mamba 的线性递推：
    h_t = a_t * h_{t-1} + b_t
    y_t = C_t · h_t

其中 a_t = exp(dt_t * A)，b_t = dt_t * B_t * x_t。

块内使用 log 空间的累积和：
    h_t = exp(cum_t) * (h_start + Σ_{s≤t} b_s * exp(-cum_s)),  cum_t = Σ_{r≤t} log a_r
块间传递隐状态。为保证 float32 下 exp(-cum) 不溢出，chunk 长度会根据当前
batch 的 max(|dt| * |A|) 自适应缩小，使单个 chunk 内的 |cum| 不超过 60。
该实现不依赖 CUDA/triton，可在 CPU/MPS 上运行。
"""

from __future__ import annotations

import torch


def selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *,
    chunk_size: int = 32,
    max_log_range: float = 60.0,
) -> torch.Tensor:
    """Selective scan.

    Args:
        x: (B, D, T)
        dt: (B, D, T), positive
        A: (D, N), negative
        B: (B, N, T)
        C: (B, N, T)
        D: (D,) optional skip connection
        chunk_size: maximum temporal chunk length
        max_log_range: bound on |cumulative log a| inside one chunk

    Returns:
        y: (B, D, T)
    """
    if x.shape != dt.shape:
        raise ValueError(f"x/dt shape mismatch: {x.shape} vs {dt.shape}")
    if x.dim() != 3 or A.dim() != 2:
        raise ValueError("expected x/dt (B,D,T), A (D,N)")

    batch, dim, length = x.shape
    state = A.shape[1]
    if B.shape != (batch, state, length) or C.shape != (batch, state, length):
        raise ValueError(f"B/C must be {(batch, state, length)}, got {B.shape}, {C.shape}")

    # 保守估计：取当前 batch 中最大的单步 |dt*A|，据此限制 chunk 长度。
    max_step = float(dt.detach().abs().amax() * A.detach().abs().amax())
    if max_step > 0:
        chunk_size = max(1, min(chunk_size, int(max_log_range / max_step)))

    y = torch.empty_like(x)
    h = x.new_zeros(batch, dim, state)

    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        dt_chunk = dt[:, :, start:end]  # (B, D, L)
        x_chunk = x[:, :, start:end]
        b_chunk = B[:, :, start:end].transpose(1, 2)  # (B, L, N)
        c_chunk = C[:, :, start:end].transpose(1, 2)  # (B, L, N)

        log_a = dt_chunk.unsqueeze(-1) * A[None, :, None, :]  # (B, D, L, N)
        cumulative = torch.cumsum(log_a, dim=2)
        b = dt_chunk.unsqueeze(-1) * x_chunk.unsqueeze(-1) * b_chunk.unsqueeze(1)
        weighted = torch.cumsum(b * torch.exp(-cumulative), dim=2)

        h_chunk = torch.exp(cumulative) * (h.unsqueeze(2) + weighted)
        y[:, :, start:end] = (h_chunk * c_chunk.unsqueeze(1)).sum(dim=-1)
        h = h_chunk[:, :, -1]

    if D is not None:
        y = y + x * D[None, :, None]
    return y
