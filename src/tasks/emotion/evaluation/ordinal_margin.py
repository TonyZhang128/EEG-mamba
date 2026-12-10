"""Exact conditional support for three ordered categories in small rectangles."""

from itertools import product

import numpy as np

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, RowTransitions


class OrdinalFiber(MarginFiber):
    """Fix ordinal row/column totals and the number of top-category observations."""

    def __init__(self, table, mask=None):
        table = np.asarray(table)
        if table.ndim != 2 or not all(1 <= n <= 4 for n in table.shape):
            raise ValueError("Ordinal support requires at most four rows and four columns")
        mask = np.ones(table.shape, dtype=bool) if mask is None else np.asarray(mask)
        if mask.shape != table.shape or mask.dtype != np.bool_:
            raise ValueError("Ordinal mask must be boolean and shape-compatible")
        if not np.isin(table[mask], [0, 1, 2]).all():
            raise ValueError("Observed ordinal ratings must be 0, 1 or 2")
        observed = np.where(mask, table, 0).astype(int)
        self.shape = table.shape
        self.mask = mask.copy()
        n, m = self.shape
        self.steps = []
        radix = 2 * n + 1
        digits = radix ** np.arange(m)
        top_digit = radix**m
        remaining = np.array([observed.sum(axis=0) @ digits + top_digit * (observed == 2).sum()])
        all_rows = np.array(list(product([0, 1, 2], repeat=m)))
        suffix = np.cumsum(mask[::-1], axis=0, dtype=int)[::-1] - mask
        for i in range(n):
            patterns = all_rows[
                (all_rows.sum(axis=1) == observed[i].sum())
                & (all_rows[:, ~mask[i]] == 0).all(axis=1)
            ]
            counts = (patterns == 2).sum(axis=1)
            residue = remaining[:, None] // digits % radix
            left = residue[:, None, :] - patterns[None]
            allowed = ((left >= 0) & (left <= 2 * suffix[i])).all(axis=-1)
            outstanding = remaining[:, None] // top_digit - counts
            allowed &= (outstanding >= 0) & (outstanding <= suffix[i].sum())
            parent, pattern_index = np.nonzero(allowed)
            offsets = (patterns @ digits + top_digit * counts)[pattern_index]
            states, child = np.unique(remaining[parent] - offsets, return_inverse=True)
            self.steps.append(
                RowTransitions(parent, child, pattern_index, patterns, len(remaining), len(states))
            )
            remaining = states
        if not np.array_equal(remaining, [0]):
            raise RuntimeError("Observed ordinal margins are infeasible")
        self.log_size = float(self.log_partition(np.zeros(self.shape)))
