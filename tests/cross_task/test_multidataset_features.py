from __future__ import annotations

import numpy as np

from src.common.baselines.linear_svc import fit_baseline
from src.common.features.bandpower import bandpower, flatten_features, hjorth
from src.common.features.riemannian import (
    covariance_names,
    covariance_vectors,
    fit_tangent,
    transform_tangent,
)
from src.common.preprocess.arms import zscore_windows
from src.common.preprocess.masks import (
    all_valid_frame,
    mask_frame,
    window_reasons,
)
from src.common.preprocess.types import Window

BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 14.0), "beta": (14.0, 30.0), "gamma": (30.0, 45.0)}


def _windows(n: int = 3) -> list[Window]:
    return [Window("rec", "r00", "sub", i * 512, (i + 1) * 512, i % 2, f"c{i % 2}") for i in range(n)]


def test_bandpower_and_hjorth_shapes() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3, 512)).astype(np.float32)
    bp, names = bandpower(x, 128, BANDS)
    hj, _ = hjorth(x)
    assert bp.shape == (5, 3, 5)
    assert names == list(BANDS)
    assert hj.shape == (5, 3, 3)
    assert np.allclose(hj[:, :, 0], x.var(axis=-1), rtol=1e-5)
    values, feature_names = flatten_features(bp, hj, ["a", "b", "c"], names)
    assert values.shape == (5, 24)
    assert len(feature_names) == 24


def test_a3_activity_is_constant_and_dropped() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 3, 512)).astype(np.float32)
    z = zscore_windows(x)
    assert np.allclose(z.mean(axis=-1), 0.0, atol=1e-5)
    assert np.allclose(z.std(axis=-1), 1.0, atol=1e-5)
    bp, names = bandpower(z, 128, BANDS)
    hj, _ = hjorth(z)
    values, feature_names = flatten_features(bp, hj[:, :, 1:], ["a", "b", "c"], names, ["mobility", "complexity"])
    assert values.shape == (2, 21)
    assert "hjorth_activity__a" not in feature_names


def test_riemannian_covariance_and_tangent_shapes() -> None:
    rng = np.random.default_rng(2)
    train = rng.normal(size=(8, 4, 256)).astype(np.float32)
    test = rng.normal(size=(3, 4, 256)).astype(np.float32)
    cov_train = covariance_vectors(train)
    cov_test = covariance_vectors(test)
    assert cov_train.shape == (8, 10)
    assert len(covariance_names(["a", "b", "c", "d"])) == 10
    model = fit_tangent(cov_train)
    tangent = transform_tangent(model, cov_test)
    assert tangent.shape[0] == 3


def test_scaler_is_fit_on_train_only() -> None:
    rng = np.random.default_rng(3)
    x_train = rng.normal(loc=0.0, scale=1.0, size=(40, 3))
    x_test = rng.normal(loc=10.0, scale=5.0, size=(10, 3))
    y_train = np.array([0, 1] * 20)
    scaler, _ = fit_baseline(x_train, y_train)
    means = scaler.named_steps["scale"].mean_
    assert np.allclose(means, x_train.mean(axis=0))
    assert not np.allclose(means, np.vstack([x_train, x_test]).mean(axis=0))


def test_artifact_rules_hard_reject_only_flat_nonfinite_clipping() -> None:
    good = np.random.default_rng(4).normal(size=(1, 2, 64)).astype(np.float32)
    clipped = np.zeros_like(good, dtype=bool)
    stats = {"median": np.zeros(2), "mad": np.ones(2), "abs_p9999": 10.0}

    flat = good.copy()
    flat[:, 0, :] = 0.0
    reasons = window_reasons(flat, clipped, stats, use_amp_mad=False)[0]
    assert reasons["flat"] and not reasons["valid"]

    nonfinite = good.copy()
    nonfinite[0, 0, 0] = np.nan
    reasons = window_reasons(nonfinite, clipped, stats, use_amp_mad=False)[0]
    assert reasons["nonfinite"] and not reasons["valid"]

    clipped_hit = clipped.copy()
    clipped_hit[0, 0, 0] = True
    reasons = window_reasons(good, clipped_hit, stats, use_amp_mad=False)[0]
    assert reasons["clipped"] and not reasons["valid"]

    high = good.copy()
    high[0, 0, 0] = 1e9
    reasons = window_reasons(high, clipped, stats, use_amp_mad=False)[0]
    assert reasons["high_amplitude"] and reasons["valid"]

    amp = good.copy()
    amp[0, 0, :2] = 1e6
    reasons = window_reasons(amp, clipped, stats, use_amp_mad=True)[0]
    assert reasons["amp_mad"] and reasons["valid"]

    one_channel_clipped = clipped.copy()
    one_channel_clipped[0, 0, :] = True
    window_level = window_reasons(good, one_channel_clipped, stats, use_amp_mad=False)[0]
    assert not window_level["valid"]
    channel_level = window_reasons(
        good,
        one_channel_clipped,
        stats,
        use_amp_mad=False,
        channel_level=True,
        min_valid_channels=1,
        channel_names=["a", "b"],
    )[0]
    assert channel_level["valid"]
    assert channel_level["valid_channels"] == 1
    assert channel_level["invalid_channels"] == "a"


def test_all_arms_share_candidate_window_ids() -> None:
    windows = _windows(4)
    reasons = [
        {
            "flat": False,
            "nonfinite": False,
            "clipped": False,
            "high_amplitude": False,
            "amp_mad": False,
            "valid": True,
            "reasons": "",
        }
    ] * 4
    a0 = all_valid_frame(windows, "A0")
    a2 = mask_frame(windows, reasons, "A2")
    assert set(a0.window_id) == set(a2.window_id) == {w.window_id for w in windows}


def test_imputer_and_scaler_fit_on_train_only() -> None:
    train = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    test = np.array([[1000.0, -1000.0], [2000.0, -2000.0]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    scaler, _ = fit_baseline(train, y)
    imputer = scaler.named_steps["impute"]
    scale = scaler.named_steps["scale"]
    assert np.allclose(imputer.statistics_[0], np.nanmedian(train[:, 0]))
    assert np.allclose(imputer.statistics_[1], np.nanmedian(train[:, 1]))
    assert np.allclose(scale.mean_, imputer.transform(train).mean(axis=0))
    before = scale.mean_.copy()
    scaler.transform(test)
    assert np.allclose(scale.mean_, before)
