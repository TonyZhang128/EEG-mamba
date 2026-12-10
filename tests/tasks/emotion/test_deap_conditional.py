from itertools import product

import numpy as np
from scipy.special import expit

from src.tasks.emotion.models.deap_conditional import difference, quartets
from tools.emotion.deap_conditional_eeg import folds, two_way_draws


def test_quartets_select_only_the_two_balanced_patterns():
    accepted = {}
    for candidate in product([0, 1], repeat=4):
        index, diagonal = quartets(np.reshape(candidate, (2, 2)))
        if len(index):
            np.testing.assert_array_equal(index, [[0, 1, 0, 1]])
            accepted[candidate] = diagonal.item()
    assert accepted == {(1, 0, 0, 1): 1, (0, 1, 1, 0): 0}


def test_logistic_odds_cancel_both_additive_offsets():
    logits = np.array([[0.1, -0.7], [0.4, 0.5]])
    shifts = np.array([2.5, -1.5])[:, None] + np.array([1.0, 2.0])
    idx = np.array([[0, 1, 0, 1]])
    p = expit(logits + shifts)
    diagonal = p[0, 0] * (1 - p[0, 1]) * (1 - p[1, 0]) * p[1, 1]
    other = (1 - p[0, 0]) * p[0, 1] * p[1, 0] * (1 - p[1, 1])
    np.testing.assert_allclose(diagonal / (diagonal + other), expit(difference(logits, idx)).item())
    np.testing.assert_allclose(difference(logits + shifts, idx), difference(logits, idx))


def test_crossed_splits_hold_out_both_axes_and_cover_every_trial_once():
    cfg = {"split_seed": 20261202, "subject_folds": 4, "video_folds": 5}
    expected_volumes = {False: (20, (24, 32), (8, 8)), True: (10, None, None)}
    for site, (n_cells, train_shape, test_shape) in expected_volumes.items():
        cfg["site_holdout"] = site
        coverage = np.zeros((32, 40), dtype=int)
        splits = list(folds(32, 40, cfg))
        assert len(splits) == n_cells
        for _, ts, tv, ss, sv in splits:
            assert not set(ts) & set(ss)
            assert not set(tv) & set(sv)
            if site:
                assert (len(ts), len(ss)) in {(22, 10), (10, 22)}
            else:
                assert (len(ts), len(tv)) == train_shape
                assert (len(ss), len(sv)) == test_shape
            coverage[np.ix_(ss, sv)] += 1
        np.testing.assert_array_equal(coverage, 1)


def test_two_axis_bootstrap_weights_reuse_each_row_and_column_index():
    from pandas import DataFrame

    frame = DataFrame({"s0": [0, 0], "s1": [1, 2], "v0": [0, 1], "v1": [1, 2]})
    stats = np.array([[1, 3], [2, 10]])
    row_weights = np.array([[1, 2, 1], [3, 0, 0]])
    col_weights = np.array([[2, 1, 3], [1, 1, 1]])
    np.testing.assert_allclose(
        two_way_draws(frame, stats, row_weights, col_weights),
        [[(4 + 6) / 7, (12 + 30) / 7]],
    )


def test_train_only_temperature_scale_can_shrink_to_chance_or_hit_interior():
    from tools.emotion.deap_conditional_calibration import shrinkage

    logits = np.full(4, 2.0)
    assert shrinkage(logits, np.zeros(4)) == 0.0
    assert shrinkage(logits, np.ones(4)) == 1.0
    np.testing.assert_allclose(shrinkage(logits, np.array([1, 1, 1, 0])), np.log(3) / 2)
