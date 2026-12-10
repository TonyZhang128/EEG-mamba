from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.tasks.emotion.evaluation.fixed_margin import log_e
from src.tasks.emotion.evaluation.margin_confidence import DirectionalBlock, confidence_set
from src.tasks.emotion.evaluation.ordinal_margin import OrdinalFiber


def exact_ordinal_tables(y, mask):
    candidates = np.zeros((3 ** int(mask.sum()), *y.shape), dtype=int)
    candidates[:, mask] = list(product([0, 1, 2], repeat=int(mask.sum())))
    a = np.where(mask, y, 0)
    return candidates[
        (candidates.sum(axis=1) == a.sum(axis=0)).all(axis=1)
        & (candidates.sum(axis=2) == a.sum(axis=1)).all(axis=1)
        & ((candidates == 2).sum(axis=(1, 2)) == (a == 2).sum())
    ]


def test_ordinal_partition_and_moments_match_enumeration():
    y = np.array([[1, 2, 0], [2, 1, 1], [0, 1, 2]])
    mask = np.ones(y.shape, dtype=bool)
    mask[0, 2] = False
    h = np.arange(9).reshape(3, 3) ** 2 / 12
    tables = exact_ordinal_tables(y, mask)
    fiber = OrdinalFiber(y, mask)
    scores = np.einsum("tij,ij->t", tables, np.where(mask, h, 0))
    np.testing.assert_allclose(fiber.log_size, np.log(len(tables)))
    np.testing.assert_allclose(fiber.log_partition(h), logsumexp(scores))
    np.testing.assert_allclose(fiber.cell_mean(), tables.mean(axis=0))
    np.testing.assert_array_equal(fiber.variable_cells(), np.ptp(tables, axis=0) > 0)
    shift = [1, -2, 3]
    np.testing.assert_allclose(log_e(fiber, y, h + shift), log_e(fiber, y, h))
    sample = fiber.sample(100, np.random.default_rng(7), scores=h)
    assert set(map(tuple, sample.reshape(len(sample), -1))) <= set(
        map(tuple, tables.reshape(len(tables), -1))
    )


def test_fixed_mixture_inverse_is_unit_expectation_at_every_null_coefficient():
    y = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0]])
    mask = np.ones(y.shape, dtype=bool)
    h = np.array([[1, 2, -1], [1, -2, 1], [0, 3, 1]], dtype=float)
    fiber = OrdinalFiber(y, mask)
    outcomes = exact_ordinal_tables(y, mask)
    statistic = np.einsum("tij,ij->t", outcomes, h)
    models = [DirectionalBlock([(fiber, h)], x, [-1, 0, 1]) for x in statistic]
    for beta in (-0.5, 0.0, 0.7):
        probabilities = np.exp(beta * statistic - fiber.log_partition(beta * h))
        expected = np.exp([model.log_e(beta) for model in models]) @ probabilities
        np.testing.assert_allclose(expected, 1)
    endpoints = confidence_set(models[0].log_e)
    assert endpoints["lo"] <= endpoints["minimum_beta"] <= endpoints["hi"]
