"""Fixed classical baseline: train-fold median imputation + StandardScaler + LinearSVC."""

from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC

from src.common.preprocess.fold import standardizer


def fit_baseline(x_train: np.ndarray, y_train: np.ndarray, *, c: float = 1.0):
    """Fit the scaler and classifier on training-fold rows only."""
    scaler = standardizer().fit(np.asarray(x_train))
    clf = LinearSVC(C=c, class_weight="balanced", max_iter=10000).fit(
        scaler.transform(np.asarray(x_train)), np.asarray(y_train)
    )
    return scaler, clf


def predict_baseline(scaler, clf, x: np.ndarray) -> np.ndarray:
    return clf.predict(scaler.transform(np.asarray(x)))


def decision_baseline(scaler, clf, x: np.ndarray) -> np.ndarray:
    return clf.decision_function(scaler.transform(np.asarray(x)))
