"""Fold-scoped preprocessing: fit on training rows, reuse for every split.

Every step follows the scikit-learn ``fit`` / ``transform`` contract.  ``fit``
is called with training-fold rows only; validation and test rows are passed to
``transform`` and never change the fitted statistics.
"""

from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class FoldTransform:
    """Ordered fitted transformers with a single fold-local fit scope."""

    def __init__(self, steps: list[tuple[str, object]]) -> None:
        self.steps = list(steps)

    @property
    def named_steps(self) -> dict[str, object]:
        """Pipeline-compatible name -> fitted step mapping."""
        return dict(self.steps)

    def fit(self, x: np.ndarray, y: np.ndarray | None = None) -> FoldTransform:
        z = np.asarray(x)
        for _, step in self.steps:
            z = step.fit_transform(z, y)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = np.asarray(x)
        for _, step in self.steps:
            z = step.transform(z)
        return z


def standardizer() -> FoldTransform:
    """Median imputation followed by ``StandardScaler``, fitted on train rows."""
    return FoldTransform(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
