"""Measure a separate DEAP sensor modality under the same conditional endpoint."""

from pathlib import Path

import numpy as np
import scipy.io
import yaml

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from tools.emotion.deap_conditional_eeg import CONFIG, OUTPUT, predict, summarize
from tools.emotion.deap_diagnostic_run import dump, load, recording
from tools.emotion.prepare_deap import BASELINE_SAMPLES, PERIPHERAL_CHANNELS, SAMPLE_RATE

SOURCE = Path("data/deapdata")
SOURCE_MANIFEST = Path("data/processed/deap/source_sha256.json")
FEATURE_NAMES = ("ocular_muscular", "autonomic")


def trial_features(signal):
    baseline = signal[..., :BASELINE_SAMPLES]
    response = signal[..., BASELINE_SAMPLES:]
    mean = response.mean(axis=-1)
    edge = 10 * SAMPLE_RATE
    return np.stack(
        [
            mean,
            response.std(axis=-1),
            mean - baseline.mean(axis=-1),
            response[..., -edge:].mean(axis=-1) - response[..., :edge].mean(axis=-1),
            np.sqrt(np.mean(np.diff(response, axis=-1) ** 2, axis=-1)),
            response.reshape(*response.shape[:-1], -1, SAMPLE_RATE).mean(-1).std(-1),
        ],
        axis=-1,
    )


def read_trials(cache):
    input_sha = load(SOURCE_MANIFEST)
    features = []
    verified = {}
    for subject, name in enumerate(cache.subject_ids):
        source = SOURCE / f"{name}.mat"
        digest = sha256(source)
        if digest != input_sha[source.name]:
            raise OSError(f"DEAP source digest mismatch for {source.name}")
        verified[source.name] = digest
        data = scipy.io.loadmat(source, variable_names=("data", "labels"))
        np.testing.assert_array_equal(data["labels"].astype(cache.y.dtype), cache.y[subject])
        features.append(trial_features(data["data"][:, 32:]))
    features = np.stack(features)
    if not np.isfinite(features).all():
        raise ArithmeticError("Non-finite peripheral features")
    return features, verified


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    cache = load_deap_cache()
    subjects, videos = cache.y.shape[:2]
    meta = {**cfg, "config_sha256": sha256(CONFIG), "peripheral_channels": PERIPHERAL_CHANNELS}
    with recording("conditional-peripheral", meta, output_root=OUTPUT) as out:
        features, verified = read_trials(cache)
        dump(out / "raw_input_sha256.json", verified)
        groups = [part.reshape(subjects, videos, -1) for part in np.split(features, 2, axis=-2)]
        rows = predict(groups, (cache.y > 5).astype(int), cfg, out, feature_names=FEATURE_NAMES)
        rows.to_csv(out / "quartet_predictions.csv.gz", index=False)
        summarize(rows, subjects, videos, cfg, out, feature_names=FEATURE_NAMES)


if __name__ == "__main__":
    main()
