"""Conditional trial contrasts for a complete participant-by-stimulus grid."""

from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression


def quartets(labels):
    """Return eligible (row0, row1, col0, col1) indices and the main-diagonal label."""
    row_pairs = np.array(list(combinations(range(labels.shape[0]), 2)), dtype=int)
    col_pairs = np.array(list(combinations(range(labels.shape[1]), 2)), dtype=int)
    row0, row1 = np.repeat(row_pairs, len(col_pairs), axis=0).T
    col0, col1 = np.tile(col_pairs, (len(row_pairs), 1)).T
    a, b = labels[row0, col0], labels[row0, col1]
    c, d = labels[row1, col0], labels[row1, col1]
    eligible = (a == d) & (b == c) & (a != b)
    return np.column_stack([row0, row1, col0, col1])[eligible], a[eligible]


def difference(values, indices):
    """Take the same signed 2×2 contrast for features or scalar logits."""
    row0, row1, col0, col1 = indices.T
    return (values[row0, col0] - values[row0, col1]) - (values[row1, col0] - values[row1, col1])


def fit_trial_logit(features, labels, ridge, *, intercept):
    estimator = LogisticRegression(
        C=1.0 / (ridge * len(labels)),
        fit_intercept=intercept,
        max_iter=1000,
        tol=1e-8,
    )
    estimator.fit(features, labels)
    if estimator.n_iter_[0] >= estimator.max_iter:
        raise RuntimeError("Logistic regression did not converge")
    return estimator.coef_[0], float(estimator.intercept_[0])
