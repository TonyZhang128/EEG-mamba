import numpy as np
import torch

from src.common.models.fat import FAT
from src.tasks.emotion.dataset.fat_features import FAT_BANDS_HZ, extract_trial_features, rts_smooth
from src.tasks.emotion.models.deap_baselines import build_baseline


def test_rts_smoother_keeps_constant_series():
    values = np.full(11, 2.5)
    np.testing.assert_allclose(rts_smooth(values), values)


def test_rts_smoother_reduces_pointwise_noise():
    rng = np.random.default_rng(0)
    trend = np.linspace(0, 1, 59)
    noisy = trend + rng.normal(scale=0.3, size=59)
    smoothed = rts_smooth(noisy)
    assert np.mean((smoothed - trend) ** 2) < np.mean((noisy - trend) ** 2)


def test_fat_trial_features_shape_and_finiteness():
    trial = np.random.default_rng(0).normal(size=(32, 8064)).astype(np.float32)
    features = extract_trial_features(trial)
    assert features.shape == (59, 32, len(FAT_BANDS_HZ))
    assert np.isfinite(features).all()


def test_fat_forward_and_gradients():
    model = FAT(n_chans=32, n_features=5, n_outputs=2)
    x = torch.randn(4, 32, 5, requires_grad=True)
    logits = model(x)
    assert logits.shape == (4, 2)
    logits.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_benchmark_registry_builds_new_models():
    raw = build_baseline(
        "eegconformer",
        "raw",
        (32, 128),
        128,
        [f"C{i}" for i in range(32)],
        {
            "n_filters_time": 20,
            "filter_time_length": 25,
            "pool_time_length": 25,
            "pool_time_stride": 5,
            "att_depth": 2,
            "att_heads": 5,
        },
    )
    assert raw(torch.randn(2, 32, 128)).shape == (2, 2)
    features = build_baseline("fat", "de_lds", (32, 5), 128, [f"C{i}" for i in range(32)], {})
    assert features(torch.randn(2, 32, 5)).shape == (2, 2)
