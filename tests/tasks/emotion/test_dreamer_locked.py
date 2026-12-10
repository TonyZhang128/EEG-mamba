import numpy as np
from scipy.io import savemat

from tools.emotion.evaluate_dreamer_locked import RAW_CHANNELS, evaluate, read_signals, run_scores


def test_mat_fixture_with_missing_trial_preserves_indices_and_frozen_scores(tmp_path):
    cfg = {
        "sfreq": 128,
        "stimulus_seconds": 1,
        "channels": list(reversed(RAW_CHANNELS)),
        "bands_hz": [[4, 8]],
        "dreamer_threshold": 3,
        "alpha_per_task": 0.025,
        "split_seed": 12,
        "scales": [0.125, 0.5, 1.0],
    }
    subjects = np.empty((1, 3), dtype=object)
    for s in range(3):
        stimulus = np.empty((3, 1), dtype=object)
        for v in range(3):
            assert 0 <= s + v <= 4
            raw = np.tile(np.arange(14), (128, 1)) + s * v
            stimulus[v, 0] = raw if (s, v) != (0, 2) else np.empty((0, 14))
        subjects[0, s] = {
            "EEG": {"stimuli": stimulus},
            "ScoreValence": np.array([2, 5, 2]) if s % 2 else np.array([5, 2, 4]),
            "ScoreArousal": np.array([3, 4, 4]),
        }
    path = tmp_path / "synthetic.mat"
    savemat(path, {"DREAMER": {"Data": subjects, "EEG_SamplingRate": 128}})
    x, y, audit = read_signals(path, cfg, expected=(3, 3), feature_fn=lambda x, _: x.mean(axis=1))
    np.testing.assert_array_equal(x[1, 1], np.arange(13, -1, -1) + 1)
    assert np.isnan(x[0, 2]).all()
    assert audit["missing_eeg"] == 1
    assert y.shape == (3, 3, 2)
    probe = {"mean": np.zeros(14), "scale": np.ones(14)}
    for task in ("valence", "arousal"):
        probe.update({f"{task}_coefficients": np.zeros(14), f"{task}_intercept": 1.0})
    scores = run_scores(x, probe)
    for mode in ("mean", "joint"):
        summary, blocks = evaluate(scores, y, cfg, mode)
        np.testing.assert_allclose(summary["e"], 1)
        np.testing.assert_allclose(summary["direction_p"], 1)
        np.testing.assert_array_equal(blocks["cells"], [8, 8])
