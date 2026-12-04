"""Support dimension and bounded-tilt sensitivity for fixed-margin inference."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit


def support_dimension(variable):
    """Dimension of the cycle space on edges able to change their labels."""
    variable = np.asarray(variable, dtype=bool)
    active = variable[variable.any(axis=1)][:, variable.any(axis=0)]
    if not active.size:
        return 0
    n, m = active.shape
    adjacency = np.block([[np.zeros((n, n)), active], [active.T, np.zeros((m, m))]])
    components = connected_components(adjacency, directed=False, return_labels=False)
    return int(active.sum() - n - m + components)


def sensitivity_p(p, oscillation):
    """Sharp event-probability bound for a density tilt of bounded log-range."""
    p, osc = np.asarray(p, dtype=float), np.asarray(oscillation, dtype=float)
    if not np.isfinite(osc).all() or not np.isfinite(p).all():
        raise ValueError("Probabilities and oscillations must be finite")
    if np.any((p < 0) | (p > 1)) or np.any(osc < 0):
        raise ValueError("Probabilities must be in [0,1] and oscillation nonnegative")
    return np.where(osc == 0, p, expit(logit(p) + osc))


def critical_oscillation(p, alpha):
    if not 0 <= p <= 1 or not 0 < alpha < 1:
        raise ValueError("Invalid probability or test size")
    return max(0.0, float(logit(alpha) - logit(p)))


def cellwise_oscillation_bound(labels, variable, radius):
    """A worst-case log-range using the count of free ones and zeros."""
    if radius < 0 or not np.isfinite(radius):
        raise ValueError("Logit radius must be finite and nonnegative")
    free = np.asarray(labels)[variable]
    return float(2 * radius * min(int(free.sum()), len(free) - int(free.sum())))


def observed_interaction(scores, mask):
    """Orthogonal residual after fitting row and column main effects on observed cells."""
    scores = np.asarray(scores, dtype=float)
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or scores.shape != mask.shape or scores.ndim != 2:
        raise ValueError(
            "A boolean mask and finite observed score matrix of the same shape are required"
        )
    observed = scores[mask]
    if not np.isfinite(observed).all():
        raise ValueError("Observed scores must be finite")
    residual = np.zeros(scores.shape)
    if not len(observed):
        return residual
    row, col = np.nonzero(mask)
    n, m = scores.shape
    design = np.zeros((len(observed), n + m))
    edge = np.arange(len(observed))
    design[edge, row] = 1
    design[edge, n + col] = 1
    effects = np.linalg.lstsq(design, observed, rcond=None)[0]
    residual[mask] = observed - design @ effects
    return residual


def sharp_cellwise_oscillation(labels, mask, radii=1.0):
    """Sharp worst-case log-range from a bounded perturbation on accessible cells."""
    label = np.asarray(labels)
    mask = np.asarray(mask)
    if label.ndim != 2 or mask.shape != label.shape or mask.dtype != np.bool_:
        raise ValueError("Binary labels and a boolean observation mask are required")
    observed_label = label[mask]
    weight = np.broadcast_to(np.asarray(radii, dtype=float), label.shape)[mask]
    if not np.isin(observed_label, [0, 1]).all() or not np.isfinite(weight).all():
        raise ValueError("Observed labels must be binary and weights finite")
    if not len(weight) or not np.any(weight):
        return 0.0
    if np.any(weight < 0):
        raise ValueError("Cell-wise radii must be nonnegative")
    row, col = np.nonzero(mask)
    n, m = label.shape
    incidence = np.zeros((n + m, len(weight)))
    cells = np.arange(len(weight))
    incidence[row, cells] = 1
    incidence[n + col, cells] = 1
    requirements = 2 * (incidence @ observed_label)
    result = linprog(
        np.r_[-weight, weight],
        A_eq=np.column_stack([incidence, incidence]),
        b_eq=requirements,
        bounds=(0, 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"Conditional diameter flow failed: {result.message}")
    binary_arcs = np.rint(result.x)
    uses = binary_arcs[: len(weight)] + binary_arcs[len(weight) :]
    if not np.allclose(result.x, binary_arcs, atol=1e-7, rtol=0) or not np.array_equal(
        incidence @ uses, requirements
    ):
        raise RuntimeError("The flow solver did not produce a feasible integral optimum")
    return float(weight[uses == 1].sum())
