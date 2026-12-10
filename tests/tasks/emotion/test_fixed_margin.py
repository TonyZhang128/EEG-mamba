from itertools import product

import numpy as np
from scipy.special import expit, logsumexp

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e


def enumerate_tables(labels):
    all_tables = np.array(list(product([0, 1], repeat=labels.size))).reshape(-1, *labels.shape)
    row_match = (all_tables.sum(axis=2) == labels.sum(axis=1)).all(axis=1)
    col_match = (all_tables.sum(axis=1) == labels.sum(axis=0)).all(axis=1)
    return all_tables[row_match & col_match]


def test_partition_and_expected_e_match_exhaustive_rectangular_enumeration():
    y = np.array([[1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 1, 0]])
    support = enumerate_tables(y)
    h = np.random.default_rng(1).normal(size=y.shape)
    fiber = MarginFiber(y)
    np.testing.assert_allclose(fiber.log_size, np.log(len(support)), atol=1e-13)
    np.testing.assert_allclose(
        fiber.log_partition(np.array([h, -h])),
        logsumexp(np.stack([(support * k).sum(axis=(1, 2)) for k in (h, -h)]), axis=1),
        atol=1e-13,
    )
    np.testing.assert_allclose(np.exp([log_e(fiber, table, h) for table in support]).mean(), 1)


def test_additive_nuisance_and_transpose_do_not_change_log_e():
    y = np.array([[1, 0, 0], [0, 1, 1]])
    h = np.array([[1.5, 0, 1.3], [0.1, 0.6, 0.9]])
    shift = np.array([10, -3])[:, None] + np.array([-4, 9, 40])
    fiber = MarginFiber(y)
    np.testing.assert_allclose(log_e(fiber, y, shift), 0, atol=1e-13)
    np.testing.assert_allclose(log_e(fiber, y, h + shift), log_e(fiber, y, h))
    np.testing.assert_allclose(log_e(MarginFiber(y.T), y.T, h.T), log_e(fiber, y, h))


def test_sampling_support_and_known_weighted_checkerboard_probability():
    y = np.eye(2, dtype=int)
    h = np.array([[1.0, -0.5], [0.25, 0.35]])
    rng = np.random.default_rng(2)
    fiber = MarginFiber(y)
    uniform = fiber.sample(20_000, rng)
    weighted = fiber.sample(20_000, rng, scores=h)
    for sample in (uniform, weighted):
        np.testing.assert_array_equal(sample.sum(axis=1), np.ones((len(sample), 2)))
        np.testing.assert_array_equal(sample.sum(axis=2), np.ones((len(sample), 2)))
    np.testing.assert_allclose(uniform[:, 0, 0].mean(), 0.5, atol=0.015)
    np.testing.assert_allclose(
        weighted[:, 0, 0].mean(), expit(h.trace() - h[0, 1] - h[1, 0]), atol=0.015
    )


def test_singleton_margin_support_has_unit_e_for_any_scores():
    y = np.array([[1, 1, 1], [0, 1, 0]])
    fiber = MarginFiber(y)
    assert fiber.log_size == 0
    h = np.random.default_rng(3).normal(size=y.shape)
    np.testing.assert_allclose(log_e(fiber, y, h), 0, atol=1e-13)
    np.testing.assert_array_equal(
        fiber.sample(10, np.random.default_rng(4)), np.broadcast_to(y, (10, *y.shape))
    )


def test_exact_null_cell_means_match_enumeration():
    y = np.array([[0, 1, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    mean = MarginFiber(y).cell_mean()
    np.testing.assert_allclose(mean, enumerate_tables(y).mean(axis=0), atol=1e-13)
    np.testing.assert_allclose(mean.sum(axis=0), y.sum(axis=0), atol=1e-13)
    np.testing.assert_allclose(mean.sum(axis=1), y.sum(axis=1), atol=1e-13)


def test_exact_tile_loss_normalization_gradient_and_additive_invariance():
    from scipy.optimize import check_grad

    from src.tasks.emotion.models.fixed_margin_probe import objective, tile_design

    y = np.indices((4, 4)).sum(axis=0) % 2
    rng = np.random.default_rng(44)
    x = rng.standard_normal((4, 4, 3))
    design, sizes = tile_design(x, y, np.random.default_rng(1))
    tiled, _ = tile_design(
        x + rng.normal(size=(4, 1, 3)) + rng.normal(size=(1, 4, 3)),
        y,
        np.random.default_rng(1),
    )
    np.testing.assert_allclose(design, tiled, atol=1e-13)
    assert sizes.item() == 90
    params = design, sizes, np.array([0]), np.log(2) / np.log(90), 0.1
    np.testing.assert_allclose(objective(np.zeros(3), *params)[0], np.log(2), atol=1e-12)
    error = check_grad(
        lambda w: objective(w, *params)[0],
        lambda w: objective(w, *params)[1],
        np.array([0.4, -0.2, 0.1]),
    )
    assert error < 1e-6


def test_global_score_repeats_training_for_every_null_label_matrix():
    from tools.emotion.deap_fixed_margin_global import block_statistics

    scores = np.arange(24.0).reshape(3, 4, 2)
    precision = np.arange(1.0, 9.0).reshape(4, 2)
    mask = np.eye(4)[[3, 2, 1, 0]]
    reference = []
    for scoring_matrix in scores:
        total = 0.0
        for block in range(4):
            fit = scoring_matrix[mask[block] > 0].sum(axis=0) * precision[block]
            total += np.dot(scoring_matrix[block], fit)
        reference.append(total)
    np.testing.assert_allclose(block_statistics(scores, precision, mask), reference)
