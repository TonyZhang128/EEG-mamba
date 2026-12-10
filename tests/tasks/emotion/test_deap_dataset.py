from pathlib import Path

import numpy as np
import pytest

from src.tasks.emotion.dataset.deap import binarize_labels, load_deap_cache, make_folds

CACHE = Path("data/processed/deap/X_eeg.npy")
requires_cache = pytest.mark.skipif(not CACHE.is_file(), reason="DEAP cache not available")


@requires_cache
def test_cache_shapes() -> None:
    cache = load_deap_cache()
    assert cache.x.shape == (32, 40, 32, 8064)
    assert cache.y.shape == (32, 40, 4)
    assert len(cache.subject_ids) == 32


def test_binarize_labels() -> None:
    labels = np.array([[5.0, 4.99, 1.0, 9.0], [4.0, 5.0, 5.0, 5.0]])
    assert binarize_labels(labels, "valence").tolist() == [1, 0]
    assert binarize_labels(labels, "arousal").tolist() == [0, 1]


@requires_cache
def test_folds_are_disjoint_and_complete() -> None:
    cache = load_deap_cache()
    folds = make_folds(cache, 0, "valence")
    assert len(folds) == 5

    all_test = np.concatenate([fold.test_index for fold in folds])
    assert sorted(all_test.tolist()) == list(range(40))
    for fold in folds:
        assert len(fold.train_index) == 32
        assert len(fold.test_index) == 8
        assert set(fold.train_index).isdisjoint(set(fold.test_index))
        assert fold.x_train.shape == (32, 32, 7680)
        assert fold.x_test.shape == (8, 32, 7680)


@requires_cache
def test_standardization_fits_train_only() -> None:
    cache = load_deap_cache()
    fold = make_folds(cache, 0, "valence")[0]
    train = fold.x_train.numpy()
    mean = train.mean(axis=(0, 2))
    std = train.std(axis=(0, 2))
    assert np.allclose(mean, 0.0, atol=1e-4)
    assert np.allclose(std, 1.0, atol=1e-3)
