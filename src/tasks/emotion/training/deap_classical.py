"""Trial-supervised DEAP linear classifiers and train-only grouped model selection."""

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def macro(y, pred):
    cm = np.bincount(2 * y + pred.astype(int), minlength=4).reshape(2, 2)
    return (cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)).sum()


def classifier(name, c, seed):
    if name.endswith("svm"):
        # Platt calibration inside libsvm sees one vector per training trial.
        return SVC(C=c, kernel="linear", probability=True, random_state=seed)
    return LogisticRegression(C=c, solver="liblinear", random_state=seed)


def probabilities(model, scaler, x):
    """Score float EEG features shaped (trials, windows, channels × bands) on CPU."""
    shape = x.shape
    scaled = scaler.transform(x.reshape(-1, shape[-1]))
    if isinstance(model, LogisticRegression):
        logits = np.einsum("ij,j->i", scaled, model.coef_[0]) + model.intercept_[0]
        p = expit(logits)
    else:
        p = model.predict_proba(scaled)[:, 1]
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ArithmeticError("Invalid window probability")
    return p.reshape(shape[:2])


def fit_model(name, x, y, subject, seed, c_grid, folds_count, archived=None):
    # One loss contribution per trial. Fit all transforms exclusively on the active training fold.
    inner = (
        GroupKFold(folds_count).split(x, y, subject)
        if len(np.unique(subject)) > 1
        else StratifiedKFold(folds_count, shuffle=True, random_state=seed).split(x, y)
    )
    folds = list(inner)
    results = {}
    for c in c_grid:
        predictions = np.empty(len(y))
        for tr, va in folds:
            scale = StandardScaler().fit(x[tr].reshape(-1, x.shape[-1]))
            model = classifier(name, c, seed).fit(scale.transform(x[tr].mean(1)), y[tr])
            predictions[va] = probabilities(model, scale, x[va]).mean(1)
        results[c] = macro(y, predictions >= 0.5)
    c = max(c_grid, key=results.get)
    scale = StandardScaler().fit(x.reshape(-1, x.shape[-1]))
    if archived is not None:
        with np.load(archived) as stats:
            mean, std = stats["mean"].reshape(-1), stats["std"].reshape(-1)
        np.testing.assert_allclose(scale.mean_, mean, atol=5e-5, rtol=1e-6)
        np.testing.assert_allclose(np.maximum(scale.scale_, 1e-6), std, atol=5e-5, rtol=1e-6)
        scale.mean_, scale.scale_ = mean, std
    model = classifier(name, c, seed).fit(scale.transform(x.mean(1)), y)
    return (
        model,
        scale,
        {
            "C": c,
            "inner_oof_f1": results,
            "folds": [{"fit": a.tolist(), "val": b.tolist()} for a, b in folds],
        },
    )
