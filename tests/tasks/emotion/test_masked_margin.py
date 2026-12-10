from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.tasks.emotion.evaluation.fixed_margin import MarginFiber, log_e
from src.tasks.emotion.evaluation.margin_sensitivity import (
    cellwise_oscillation_bound,
    critical_oscillation,
    sensitivity_p,
    support_dimension,
)
from src.tasks.emotion.models.deap_conditional import quartets
from tools.emotion.masked_margin_campaign import prepare_mask


def enumeration(y, mask):
    safe = np.where(mask, y, 0)
    all_tables = np.zeros((2 ** int(mask.sum()), *mask.shape), dtype=int)
    all_tables[:, mask] = list(product([0, 1], repeat=mask.sum()))
    return all_tables[
        (all_tables.sum(axis=1) == safe.sum(axis=0)).all(axis=1)
        & (all_tables.sum(axis=2) == safe.sum(axis=1)).all(axis=1)
    ]


def test_masked_partition_means_and_extrema_match_enumeration():
    mask = np.array([[1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]], dtype=bool)
    y = np.where(mask, np.eye(3, 4), np.nan)
    h = np.arange(12).reshape(3, 4) ** 2 / 19 - 2
    past = enumeration(y, mask)
    fiber = MarginFiber(y, mask)
    fixed = np.where(mask, h, 0)
    stats = np.einsum("dij,ij->d", past, fixed)
    np.testing.assert_allclose(fiber.log_partition(np.where(mask, h, np.nan)), logsumexp(stats))
    np.testing.assert_allclose(fiber.score_range(h), [stats.min(), stats.max()])
    np.testing.assert_allclose(fiber.cell_mean(), past.mean(axis=0))
    np.testing.assert_array_equal(fiber.variable_cells(), np.ptp(past, axis=0) > 0)
    samples = fiber.sample(199, np.random.default_rng(13), scores=h)
    assert not samples[:, ~mask].any()
    assert {(tuple(a.ravel())) for a in samples} <= {tuple(a.ravel()) for a in past}
    shift = np.array([2, -3, 14])[:, None] + np.array([-1, 2, 5, 9])
    np.testing.assert_allclose(log_e(fiber, y, h), log_e(fiber, y, h + shift))


def test_six_edge_cycle_has_information_without_complete_quartets():
    mask = np.eye(3, dtype=bool) | np.roll(np.eye(3, dtype=bool), 1, axis=1)
    y = np.eye(3)
    fiber = MarginFiber(y, mask)
    assert support_dimension(fiber.variable_cells()) == 1
    np.testing.assert_allclose(np.exp(fiber.log_size), 2)
    indices, _ = quartets(y)
    i, j, k, m = indices.T
    assert not (mask[i, k] & mask[i, m] & mask[j, k] & mask[j, m]).any()
    assert log_e(fiber, y, y) > 0
    assert cellwise_oscillation_bound(y, fiber.variable_cells(), 0.5) == 3


def test_all_missing_support_is_a_single_uninformative_layout():
    mask = np.zeros((2, 2), dtype=bool)
    y = np.full(mask.shape, np.nan)
    fiber = MarginFiber(y, mask)
    assert fiber.log_size == 0
    assert support_dimension(fiber.variable_cells()) == 0
    assert log_e(fiber, y, y) == 0


def test_tail_tilt_bound_is_sharp_and_inverts_to_critical_oscillation():
    q = 0.01
    osc = np.log(3)
    np.testing.assert_allclose(sensitivity_p(q, osc), 3 * q / (3 * q + 1 - q))
    np.testing.assert_allclose(sensitivity_p(q, critical_oscillation(q, 0.05)), 0.05)
    np.testing.assert_array_equal(sensitivity_p([0, 1], 4), [0, 1])


def test_missing_geometry_policies_share_an_observation_budget():
    rng = np.random.default_rng(19)
    for n in (6, 8):
        expected = n * round(n * 0.75)
        for mode in ("balanced_75", "random_75", "concentrated_75"):
            mask = prepare_mask(n, mode, rng)
            assert mask.sum() == expected
            if mode == "balanced_75":
                np.testing.assert_array_equal(mask.sum(axis=0), np.full(n, expected // n))
                np.testing.assert_array_equal(mask.sum(axis=1), np.full(n, expected // n))


def test_observation_projection_preserves_normalized_direction_under_additive_shifts():
    from src.tasks.emotion.evaluation.margin_sensitivity import observed_interaction

    mask = np.eye(3, dtype=bool) | np.roll(np.eye(3, dtype=bool), 1, axis=1)
    h = np.arange(9).reshape(3, 3) ** 2
    orbit = np.array([4, -4, 12])[:, None] + np.array([-8, 0, 3])
    a = observed_interaction(h, mask)
    b = observed_interaction(2.0 * h + orbit, mask)
    np.testing.assert_allclose(b, 2 * a, atol=1e-12)
    np.testing.assert_allclose(a.sum(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(a.sum(axis=1), 0, atol=1e-12)
    y = np.eye(3)
    fiber = MarginFiber(y, mask)
    np.testing.assert_allclose(log_e(fiber, y, h), log_e(fiber, y, a))


def test_conditionally_weighted_score_mean_and_variance_match_explicit_layouts():
    from scipy.special import softmax

    y = np.array([[1, 0, 1], [0, 1, 0], [0, 1, 1]])
    mask = np.ones(y.shape, dtype=bool)
    mask[0, 1] = False
    rng = np.random.default_rng(60)
    h, logit = rng.normal(size=(2, *y.shape))
    layouts = enumeration(y, mask)
    scores = np.einsum("sij,ij->s", layouts, h)
    w = softmax(np.einsum("sij,ij->s", layouts, logit))
    mean = np.sum(w * scores)
    variance = np.sum(w * (scores - mean) ** 2)
    fiber = MarginFiber(y, mask)
    np.testing.assert_allclose(fiber.score_moments(h, scores=logit), [mean, variance])


def test_weighted_diameter_flow_matches_every_pair_of_masked_layouts():
    from src.tasks.emotion.evaluation.margin_sensitivity import sharp_cellwise_oscillation

    rng = np.random.default_rng(760)
    for _ in range(12):
        shape = (3, 4)
        mask = rng.random(shape) > 0.25
        y = rng.integers(0, 2, size=shape)
        weights = rng.random(shape)
        all_layouts = enumeration(y, mask)
        distance = np.sum(np.abs(all_layouts[:, None] - all_layouts[None]) * weights, axis=(-1, -2))
        np.testing.assert_allclose(sharp_cellwise_oscillation(y, mask, weights), distance.max())


def test_zero_log_range_returns_identical_float_at_mc_threshold():
    probabilities = np.array([0.05, 0.2, 0.5, 0, 1])
    np.testing.assert_array_equal(sensitivity_p(probabilities, 0), probabilities)
