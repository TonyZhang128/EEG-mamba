"""Fixed-margin binary table likelihoods, with exact finite-state normalization."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class RowTransitions:
    parent: np.ndarray
    child: np.ndarray
    pattern_index: np.ndarray
    patterns: np.ndarray
    parent_count: int
    child_count: int


class MarginFiber:
    """Binary support on a known observation mask with the observed row/column margins."""

    def __init__(self, table, mask=None):
        table = np.asarray(table)
        if table.ndim != 2 or not all(1 <= length <= 8 for length in table.shape):
            raise ValueError("A fixed-margin rectangle must have 1–8 rows and 1–8 columns")
        mask = np.ones(table.shape, dtype=bool) if mask is None else np.asarray(mask)
        if mask.shape != table.shape or mask.dtype != np.bool_:
            raise ValueError("Observation mask must be boolean and match the table shape")
        if not np.isin(table[mask], [0, 1]).all():
            raise ValueError("Observed entries in a fixed-margin rectangle must be binary")
        self.mask = mask.copy()
        table = np.where(self.mask, table, 0).astype(int)
        rows, cols = self.shape = table.shape
        row_sums = table.sum(axis=1, dtype=int)
        column_sums = table.sum(axis=0, dtype=int)
        radix = rows + 1
        digits = radix ** np.arange(cols)
        bits = 1 << np.arange(cols)
        residual = np.array([column_sums @ digits])
        self.steps = []
        remaining_capacity = np.cumsum(self.mask[::-1], axis=0, dtype=int)[::-1] - self.mask
        for i, count in enumerate(row_sums):
            subsets = list(combinations(np.flatnonzero(self.mask[i]), count))
            patterns = np.zeros((len(subsets), cols), dtype=int)
            for index, chosen in enumerate(subsets):
                patterns[index, list(chosen)] = 1
            masks = patterns @ bits
            current = residual[:, None] // digits % radix
            available = ((current > 0) @ bits)[:, None]
            required = ((current > remaining_capacity[i]) @ bits)[:, None]
            feasible = ((available & masks) == masks) & ((required & masks) == required)
            parent, pattern_index = np.nonzero(feasible)
            offsets = patterns @ digits
            next_states, child = np.unique(
                residual[parent] - offsets[pattern_index], return_inverse=True
            )
            self.steps.append(
                RowTransitions(
                    parent, child, pattern_index, patterns, len(residual), len(next_states)
                )
            )
            residual = next_states
        if not np.array_equal(residual, [0]):
            raise RuntimeError("Observed margins have no feasible table")
        self.log_size = float(self.log_partition(np.zeros(table.shape)))

    def _scores(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape[-2:] != self.shape or not np.isfinite(scores[..., self.mask]).all():
            raise ValueError("Observed logit scores must be finite and share the rectangle shape")
        return np.where(self.mask, scores, 0)

    def log_partition(self, scores):
        scores = self._scores(scores)
        batch = scores.reshape(-1, *self.shape)
        masses = np.zeros((1, len(batch)))
        for i, step in enumerate(self.steps):
            weights = step.patterns @ batch[:, i, :].T
            next_mass = np.full((step.child_count, len(batch)), -np.inf)
            np.logaddexp.at(
                next_mass, step.child, masses[step.parent] + weights[step.pattern_index]
            )
            masses = next_mass
        return masses[0].reshape(scores.shape[:-2])

    def score_range(self, scores):
        """Return exact minimum and maximum linear scores on the observed support."""
        scores = self._scores(scores)
        if scores.shape != self.shape:
            raise ValueError("One score rectangle is required")
        current_min = current_max = np.zeros(1)
        for i, step in enumerate(self.steps):
            edges = (step.patterns @ scores[i])[step.pattern_index]
            next_min = np.full(step.child_count, np.inf)
            next_max = np.full(step.child_count, -np.inf)
            np.minimum.at(next_min, step.child, current_min[step.parent] + edges)
            np.maximum.at(next_max, step.child, current_max[step.parent] + edges)
            current_min, current_max = next_min, next_max
        return float(current_min[0]), float(current_max[0])

    def score_moments(self, statistic, *, scores=None):
        """Mean and variance of a linear statistic under a fixed-margin tilt."""
        statistic = self._scores(statistic)
        logits = np.zeros(self.shape) if scores is None else self._scores(scores)
        if statistic.shape != self.shape or logits.shape != self.shape:
            raise ValueError("One statistic and score rectangle are required")
        mass, mean, variance = np.zeros(1), np.zeros(1), np.zeros(1)
        for i, step in enumerate(self.steps):
            edge_value = (step.patterns @ statistic[i])[step.pattern_index]
            edge_mass = mass[step.parent] + (step.patterns @ logits[i])[step.pattern_index]
            next_mass = np.full(step.child_count, -np.inf)
            np.logaddexp.at(next_mass, step.child, edge_mass)
            probs = np.exp(edge_mass - next_mass[step.child])
            center = mean[step.parent] + edge_value
            next_mean = np.bincount(step.child, weights=probs * center, minlength=step.child_count)
            within = variance[step.parent] + (center - next_mean[step.child]) ** 2
            next_variance = np.bincount(
                step.child, weights=probs * within, minlength=step.child_count
            )
            mass, mean, variance = next_mass, next_mean, next_variance
        return float(mean[0]), float(variance[0])

    def variable_cells(self):
        """Locate cells taking both labels on the exact conditional support."""
        reaches_end = np.ones(1, dtype=bool)
        rows = []
        for step in reversed(self.steps):
            viable = reaches_end[step.child]
            patterns = step.patterns[step.pattern_index[viable]]
            if not len(patterns):
                raise RuntimeError("No path reaches the observed margins")
            rows.append(np.ptp(patterns, axis=0) > 0)
            reaches_end = np.zeros(step.parent_count, dtype=bool)
            np.logical_or.at(reaches_end, step.parent, viable)
        return np.stack(rows[::-1])

    def cell_mean(self):
        """Exact marginal inclusion probabilities under the uniform null."""
        forwards = [np.zeros(1)]
        for step in self.steps:
            after = np.full(step.child_count, -np.inf)
            np.logaddexp.at(after, step.child, forwards[-1][step.parent])
            forwards.append(after)
        after = np.zeros(1)
        means = []
        for index in reversed(range(len(self.steps))):
            step = self.steps[index]
            edge_log_count = forwards[index][step.parent] + after[step.child]
            pattern_probability = np.bincount(
                step.pattern_index,
                weights=np.exp(edge_log_count - self.log_size),
                minlength=len(step.patterns),
            )
            means.append(pattern_probability @ step.patterns)
            before = np.full(step.parent_count, -np.inf)
            np.logaddexp.at(before, step.parent, after[step.child])
            after = before
        return np.stack(means[::-1])

    def sample(self, size, rng, *, scores=None):
        if scores is None:
            scores = np.zeros(self.shape)
        scores = self._scores(scores)
        if size < 1 or scores.shape != self.shape:
            raise ValueError("Sampling requires one score rectangle and a positive size")
        back = np.zeros(1)
        choices = []
        for i, step in reversed(list(enumerate(self.steps))):
            edges = back[step.child] + (step.patterns @ scores[i])[step.pattern_index]
            back = np.full(step.parent_count, -np.inf)
            np.logaddexp.at(back, step.parent, edges)
            choices.append(edges)
        result = np.empty((size, *self.shape), dtype=np.int8)
        index = np.zeros(size, dtype=int)
        for i, (step, edge_scores) in enumerate(zip(self.steps, reversed(choices), strict=True)):
            starts = np.searchsorted(step.parent, np.arange(step.parent_count + 1))
            length = starts[index + 1] - starts[index]
            offsets = np.arange(length.max())
            edges = np.minimum(starts[index, None] + offsets, len(edge_scores) - 1)
            weights = np.where(offsets < length[:, None], edge_scores[edges], -np.inf)
            normalized = np.exp(weights - logsumexp(weights, axis=1, keepdims=True))
            cumulative = np.cumsum(normalized, axis=1)
            selected = np.minimum((cumulative < rng.random((size, 1))).sum(axis=1), length - 1)
            next_edge = edges[np.arange(size), selected]
            result[:, i] = step.patterns[step.pattern_index[next_edge]]
            index = step.child[next_edge]
        return result


def interaction(scores):
    """Remove score components constant over each fixed-margin fiber."""
    scores = np.asarray(scores, dtype=np.float64)
    return (
        scores
        - scores.mean(axis=-1, keepdims=True)
        - scores.mean(axis=-2, keepdims=True)
        + scores.mean(axis=(-1, -2), keepdims=True)
    )


def log_e(fiber, labels, scores):
    centered = interaction(fiber._scores(scores))
    observed = (centered * np.where(fiber.mask, labels, 0)).sum(axis=(-1, -2))
    return observed - fiber.log_partition(centered) + fiber.log_size
