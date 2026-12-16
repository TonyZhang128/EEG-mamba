"""Differentiable parallel scan used by the Mamba state-space layers.

The scan implementation is adapted from ``D:/PythonProject/clone/mamba/mamba_scan.py``
(``PScan``).  It evaluates the first-order recurrence

    h[t] = a[t] * h[t-1] + x[t],    h[-1] = 0

with a parallel Blelloch-style sweep.  The backward pass uses the corresponding
reverse scan, so the forward and backward passes remain parallel in the sequence
length instead of iterating over tokens in Python.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _next_power_of_two(length: int) -> int:
    if length <= 0:
        raise ValueError("parallel scan requires a non-empty sequence")
    return 1 << (length - 1).bit_length()


def _pad_to_power_of_two(tensor: torch.Tensor) -> torch.Tensor:
    target = _next_power_of_two(tensor.size(1))
    return F.pad(tensor, (0, 0, 0, 0, 0, target - tensor.size(1)), mode="constant", value=0)


class PScan(torch.autograd.Function):
    """Associative parallel scan for ``h[t] = a[t] * h[t-1] + x[t]``.

    Inputs use ``(batch, length, channels, state)`` layout.  The sequence length can
    be arbitrary; it is padded to a power of two internally with identity elements.
    """

    @staticmethod
    def _scan(a: torch.Tensor, x: torch.Tensor) -> None:
        batch, channels, length, _ = a.shape
        levels = int(math.log2(length))
        sweep_a = a
        sweep_x = x

        # Up sweep: build summaries for progressively larger power-of-two blocks.
        for _ in range(levels - 2):
            reduced = sweep_x.size(2)
            sweep_a = sweep_a.view(batch, channels, reduced // 2, 2, -1)
            sweep_x = sweep_x.view(batch, channels, reduced // 2, 2, -1)
            sweep_x[:, :, :, 1].add_(sweep_a[:, :, :, 1].mul(sweep_x[:, :, :, 0]))
            sweep_a[:, :, :, 1].mul_(sweep_a[:, :, :, 0])
            sweep_a = sweep_a[:, :, :, 1]
            sweep_x = sweep_x[:, :, :, 1]

        if sweep_x.size(2) == 4:
            sweep_x[:, :, 1].add_(sweep_a[:, :, 1].mul(sweep_x[:, :, 0]))
            sweep_a[:, :, 1].mul_(sweep_a[:, :, 0])
            sweep_x[:, :, 3].add_(
                sweep_a[:, :, 3].mul(
                    sweep_x[:, :, 2] + sweep_a[:, :, 2].mul(sweep_x[:, :, 1])
                )
            )
        elif sweep_x.size(2) == 2:
            sweep_x[:, :, 1].add_(sweep_a[:, :, 1].mul(sweep_x[:, :, 0]))
            return
        elif sweep_x.size(2) == 1:
            return

        # Down sweep: propagate prefix summaries to every position.
        step = 2 ** (levels - 2)
        sweep_a = a[:, :, step - 1 : length : step]
        sweep_x = x[:, :, step - 1 : length : step]
        sweep_x[:, :, 2].add_(sweep_a[:, :, 2].mul(sweep_x[:, :, 1]))
        sweep_a[:, :, 2].mul_(sweep_a[:, :, 1])

        for level in range(levels - 3, -1, -1):
            step = 2**level
            sweep_a = a[:, :, step - 1 : length : step]
            sweep_x = x[:, :, step - 1 : length : step]
            reduced = sweep_x.size(2)
            sweep_a = sweep_a.view(batch, channels, reduced // 2, 2, -1)
            sweep_x = sweep_x.view(batch, channels, reduced // 2, 2, -1)
            sweep_x[:, :, 1:, 0].add_(
                sweep_a[:, :, 1:, 0].mul(sweep_x[:, :, :-1, 1])
            )
            sweep_a[:, :, 1:, 0].mul_(sweep_a[:, :, :-1, 1])

    @staticmethod
    def _reverse_scan(a: torch.Tensor, x: torch.Tensor) -> None:
        batch, channels, length, _ = a.shape
        levels = int(math.log2(length))
        sweep_a = a
        sweep_x = x

        for _ in range(levels - 2):
            reduced = sweep_x.size(2)
            sweep_a = sweep_a.view(batch, channels, reduced // 2, 2, -1)
            sweep_x = sweep_x.view(batch, channels, reduced // 2, 2, -1)
            sweep_x[:, :, :, 0].add_(sweep_a[:, :, :, 0].mul(sweep_x[:, :, :, 1]))
            sweep_a[:, :, :, 0].mul_(sweep_a[:, :, :, 1])
            sweep_a = sweep_a[:, :, :, 0]
            sweep_x = sweep_x[:, :, :, 0]

        if sweep_x.size(2) == 4:
            sweep_x[:, :, 2].add_(sweep_a[:, :, 2].mul(sweep_x[:, :, 3]))
            sweep_a[:, :, 2].mul_(sweep_a[:, :, 3])
            sweep_x[:, :, 0].add_(
                sweep_a[:, :, 0].mul(
                    sweep_x[:, :, 1] + sweep_a[:, :, 1].mul(sweep_x[:, :, 2])
                )
            )
        elif sweep_x.size(2) == 2:
            sweep_x[:, :, 0].add_(sweep_a[:, :, 0].mul(sweep_x[:, :, 1]))
            return
        elif sweep_x.size(2) == 1:
            return

        step = 2 ** (levels - 2)
        sweep_a = a[:, :, 0:length:step]
        sweep_x = x[:, :, 0:length:step]
        sweep_x[:, :, 1].add_(sweep_a[:, :, 1].mul(sweep_x[:, :, 2]))
        sweep_a[:, :, 1].mul_(sweep_a[:, :, 2])

        for level in range(levels - 3, -1, -1):
            step = 2**level
            sweep_a = a[:, :, 0:length:step]
            sweep_x = x[:, :, 0:length:step]
            reduced = sweep_x.size(2)
            sweep_a = sweep_a.view(batch, channels, reduced // 2, 2, -1)
            sweep_x = sweep_x.view(batch, channels, reduced // 2, 2, -1)
            sweep_x[:, :, :-1, 1].add_(
                sweep_a[:, :, :-1, 1].mul(sweep_x[:, :, 1:, 0])
            )
            sweep_a[:, :, :-1, 1].mul_(sweep_a[:, :, 1:, 0])

    @staticmethod
    def forward(ctx, a_in: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        if a_in.ndim != 4 or a_in.shape != x_in.shape:
            raise ValueError(
                "PScan expects matching 4-D tensors (batch, length, channels, state), "
                f"got {tuple(a_in.shape)} and {tuple(x_in.shape)}"
            )
        length = x_in.size(1)
        target = _next_power_of_two(length)
        a = a_in.clone() if length == target else _pad_to_power_of_two(a_in)
        x = x_in.clone() if length == target else _pad_to_power_of_two(x_in)
        a = a.transpose(2, 1).contiguous()
        x = x.transpose(2, 1).contiguous()

        PScan._scan(a, x)
        ctx.save_for_backward(a_in, x)
        return x.transpose(2, 1)[:, :length]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        a_in, states = ctx.saved_tensors
        length = grad_output.size(1)
        target = _next_power_of_two(length)

        grad_states = grad_output.clone()
        if length != target:
            grad_states = _pad_to_power_of_two(grad_states)
            a = _pad_to_power_of_two(a_in)
        else:
            a = a_in

        grad_states = grad_states.transpose(2, 1).contiguous()
        a = a.transpose(2, 1).contiguous()
        reverse_a = F.pad(a[:, :, 1:], (0, 0, 0, 1))
        PScan._reverse_scan(reverse_a, grad_states)

        grad_a = torch.zeros_like(states)
        grad_a[:, :, 1:].add_(states[:, :, :-1] * grad_states[:, :, 1:])
        return (
            grad_a.transpose(2, 1)[:, :length],
            grad_states.transpose(2, 1)[:, :length],
        )


pscan = PScan.apply
parallel_scan = pscan
