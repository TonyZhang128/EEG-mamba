from collections import Counter

import numpy as np

from src.tasks.emotion.dataset.deap import DEAPCache
from src.tasks.emotion.dataset.deap_benchmark import (
    TrialWindowDataset,
    classify,
    correct_trial,
    make_splits,
)
from src.tasks.emotion.dataset.deap_features import extract_features, windows
from src.tasks.emotion.evaluation.deap_metrics import aggregate_trials, binary_metrics


def test_inclusive_label_bounds():
    ratings = np.zeros((1, 3, 4))
    ratings[0, :, 0] = [4.99, 5, 5.01]
    ratings[0, :, 1] = [5, 5.01, 4.99]
    cache = DEAPCache(np.empty(0), ratings, {})
    assert classify(cache, "valence", [5, 5]).tolist() == [[0, 0, 1]]
    assert classify(cache, "arousal", [5, 5.01]).tolist() == [[0, 1, 0]]
    assert classify(cache, "arousal", [4.99, 5.01]).tolist() == [[-1, 1, 0]]


def test_disjoint_and_reproducible_splits():
    labels = np.tile([0, 1, 0, 0, 1], (32, 8))
    for protocol, sizes in (("subject-dependent", [24, 8, 8]), ("subject-independent", [20, 6, 6])):
        units = list(make_splits(labels, protocol, 42))
        assert units == list(make_splits(labels, protocol, 42))
        assert units != list(make_splits(labels, protocol, 43))
        assert len(units) == (32 if protocol == "subject-dependent" else 1)
        for subject, split in units:
            partitions = [
                set(trials) if subject is not None else {s for s, _ in trials}
                for trials in split.values()
            ]
            assert list(map(len, partitions)) == sizes
            assert len(set.union(*partitions)) == sum(sizes)
            if subject is not None:
                counts = Counter(labels[s, t] for s, t in split["test"])
                assert counts[0] in (4, 5) and counts[1] in (3, 4)


def test_trial_phase_correction_and_train_only_scaling():
    sfreq = 128
    phase = np.arange(sfreq, dtype=np.float32)
    baseline = np.tile(phase, 3)
    eeg = np.stack([np.r_[baseline, np.tile(phase + level, 60)] for level in (2, 4, 100)]).reshape(
        1, 3, 1, -1
    )
    labels = np.array([[0, 1, 1]])
    cache = DEAPCache(eeg, labels, {})
    np.testing.assert_array_equal(correct_trial(eeg[0, 0], sfreq, "libeer"), 2)
    cfg = {"sfreq": sfreq, "window_seconds": 1, "stride_seconds": 0.5, "baseline": "libeer"}
    train = TrialWindowDataset(cache, labels, [(0, 0), (0, 1)], cfg, "raw")
    test = TrialWindowDataset(cache, labels, [(0, 2)], cfg, "raw")
    stats = train.fit()
    assert train.n_windows == test.n_windows == 119
    np.testing.assert_array_equal(stats, [[[3]], [[1]]])
    train.normalize(stats)
    test.normalize(stats)
    np.testing.assert_array_equal(train[0][0].numpy(), -1)
    np.testing.assert_array_equal(test[0][0].numpy(), 97)
    x, y = train.tensors()
    samples = [train[index] for index in range(len(train))]
    np.testing.assert_array_equal(x.numpy(), np.stack([sample[0].numpy() for sample in samples]))
    np.testing.assert_array_equal(y.numpy(), [sample[1] for sample in samples])
    assert x.is_contiguous()
    assert train.tensor_bytes == x.nbytes + y.nbytes


def test_feature_windows_match_raw_and_stay_finite():
    x = np.zeros((3, 256))
    bands = [[0.5, 4], [4, 8], [8, 14], [14, 30], [30, 50]]
    expected = windows(x, 128, 64).shape[:2] + (5,)
    for feature in ("de", "de_lds", "psd", "psd_lds"):
        values = extract_features(x, feature, 128, bands, 128, 64)
        assert values.shape == expected
        assert np.isfinite(values).all()


def test_trial_predictions_pool_before_metrics_and_handle_one_class():
    rows = [{"trial_index": t, "prob_high": p} for t, p in [(0, 0.1), (1, 0.6), (0, 0.5), (1, 0.8)]]
    np.testing.assert_allclose(aggregate_trials(rows, 2), [0.3, 0.7])
    one_class = binary_metrics(np.zeros(3, dtype=int), np.array([0.1, 0.2, 0.3]))
    assert one_class["macro_f1"] == 0.5
    assert one_class["roc_auc"] is None and one_class["balanced_accuracy"] is None
