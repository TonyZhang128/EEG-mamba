import itertools

import numpy as np
from scipy.stats import hypergeom
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from scripts.emotion.evaluate_deap_baselines import macro
from src.tasks.emotion.training.deap_classical import classifier, fit_model, probabilities


def test_conditional_null_has_same_mass_as_trial_label_permutations():
    labels = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 1])
    observed = []
    for perm in set(itertools.permutations(labels)):
        truth = np.array(perm)
        cm = np.bincount(2 * truth + pred, minlength=4)
        np.testing.assert_allclose(macro(cm), f1_score(truth, pred, average="macro"))
        observed.append(cm[-1])
    np.testing.assert_allclose(
        np.bincount(observed, minlength=3) / len(observed), hypergeom.pmf(np.arange(3), 5, 2, 3)
    )


def test_cv_keeps_subjects_together_and_lr_replays_probabilities():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(18, 3, 4)).astype("f4")
    subjects = np.repeat(np.arange(3), 6)
    y = np.tile([0, 1], 9)
    model, scaler, selection = fit_model("de_lr", x, y, subjects, 42, [0.1, 1.0], 3)
    for fold in selection["folds"]:
        assert set(subjects[fold["fit"]]).isdisjoint(subjects[fold["val"]])
    direct = model.predict_proba(scaler.transform(x.reshape(-1, 4)))[:, 1].reshape(18, 3)
    np.testing.assert_allclose(probabilities(model, scaler, x), direct)
    np.testing.assert_allclose(scaler.mean_, StandardScaler().fit(x.reshape(-1, 4)).mean_)
    assert classifier("de_svm", 1, 42).kernel == "linear"
