from __future__ import annotations

import numpy as np

from src.baselines.linear_svc import fit_baseline
from src.features.bandpower import bandpower, flatten_features, hjorth
from src.features.riemannian import (
    covariance_names,
    covariance_vectors,
    fit_tangent,
    transform_tangent,
)
from src.preprocess.arms import zscore_windows
from src.preprocess.masks import (
    all_valid_frame,
    mask_frame,
    window_reasons,
)
from src.preprocess.types import Window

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
    assert np.allclose(scaler.mean_, x_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, np.vstack([x_train, x_test]).mean(axis=0))


def test_artifact_rules_flag_expected_windows() -> None:
    good = np.random.default_rng(4).normal(size=(1, 2, 64)).astype(np.float32)
    flat = good.copy()
    flat[:, 0, :] = 0.0
    sat = good.copy()
    sat[0, 0, 0] = 1e9
    nonfinite = good.copy()
    nonfinite[0, 0, 0] = np.nan
    amp = np.zeros((1, 2, 64), dtype=np.float32)
    amp[0, 0, :2] = 1e6
    stats = {"median": np.zeros(2), "mad": np.ones(2), "abs_p9999": 10.0}
    codes = np.zeros((1, 2, 64), dtype=np.int16)
    reasons = window_reasons(flat, codes, stats, use_amplitude=False)[0]
    assert reasons["flat"] and not reasons["valid"]
    reasons = window_reasons(amp, codes, stats, use_amplitude=True)[0]
    assert reasons["amplitude"]
    reasons = window_reasons(nonfinite, codes, stats, use_amplitude=False)[0]
    assert reasons["nonfinite"]
    sat_codes = codes.copy()
    sat_codes[0, 0, 0] = 32767
    reasons = window_reasons(sat, sat_codes, stats, use_amplitude=False)[0]
    assert reasons["saturation"]


def test_all_arms_share_candidate_window_ids() -> None:
    windows = _windows(4)
    reasons = [{"flat": False, "saturation": False, "nonfinite": False, "amplitude": False, "valid": True, "reasons": ""}] * 4
    a0 = all_valid_frame(windows, "A0")
    a2 = mask_frame(windows, reasons, "A2")
    assert set(a0.window_id) == set(a2.window_id) == {w.window_id for w in windows}
