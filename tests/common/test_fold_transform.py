from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.common.baselines.linear_svc import fit_baseline, predict_baseline
from src.common.preprocess.fold import FoldTransform, standardizer


class _RecordingScaler:
    def fit(self, x, y=None):
        self.mean_ = float(np.asarray(x).mean())
        return self

    def transform(self, x):
        return np.asarray(x) - self.mean_

    def fit_transform(self, x, y=None):
        return self.fit(x, y).transform(x)


def test_fit_uses_training_statistics_only() -> None:
    train = np.array([[0.0], [2.0]])
    test = np.array([[10.0]])
    transform = standardizer().fit(train)
    assert np.isclose(transform.transform(test)[0, 0], 9.0)


def test_transform_does_not_refit() -> None:
    transform = FoldTransform([("record", _RecordingScaler())]).fit(
        np.array([[0.0], [2.0]])
    )
    transform.transform(np.array([[100.0]]))
    assert transform.steps[0][1].mean_ == 1.0


def test_imputer_median_comes_from_training_rows_only() -> None:
    train = np.array([[1.0], [np.nan], [5.0]])
    transform = FoldTransform([("impute", SimpleImputer(strategy="median"))]).fit(train)
    assert transform.transform(np.array([[np.nan]]))[0, 0] == 3.0


def test_fit_baseline_matches_explicit_sklearn_pipeline() -> None:
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(40, 3))
    y_train = (x_train[:, 0] > 0).astype(int)
    x_test = rng.normal(size=(7, 3))

    scaler, clf = fit_baseline(x_train, y_train)
    reference = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    ).fit(x_train)
    reference_clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=10000).fit(
        reference.transform(x_train), y_train
    )
    np.testing.assert_array_equal(
        predict_baseline(scaler, clf, x_test),
        reference_clf.predict(reference.transform(x_test)),
    )
