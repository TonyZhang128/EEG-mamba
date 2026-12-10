"""Freeze the common-montage DEAP probe before access to the external cohort."""

from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt
from sklearn.preprocessing import StandardScaler

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import TASK_TO_INDEX, load_deap_cache
from src.tasks.emotion.dataset.deap_features import extract_features
from src.tasks.emotion.models.deap_conditional import fit_trial_logit
from tools.emotion.deap_diagnostic_run import dump, recording

CONFIG = Path("configs/emotion/deap_external_locked.yaml")
OUTPUT = Path("runs/exp-011")


def trial_features(waveform, cfg):
    """Use the last 60 s of a 128 Hz stimulus, in the specified common channel order."""
    fs = cfg["sfreq"]
    size = cfg["stimulus_seconds"] * fs
    if waveform.shape[0] != len(cfg["channels"]) or waveform.shape[1] < size:
        raise ValueError("Common-montage trial has the wrong number of channels or samples")
    signal = sosfiltfilt(
        butter(3, cfg["filter_hz"], btype="bandpass", fs=fs, output="sos"),
        waveform[:, -size:],
    )
    signal -= signal.mean(axis=-1, keepdims=True)
    signal /= np.maximum(signal.std(axis=-1, keepdims=True), 1e-12)
    windows = extract_features(signal, "de", fs, cfg["bands_hz"], fs, fs)
    return windows.mean(axis=0, dtype=np.float64).ravel()


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    with recording(
        "external-probe",
        {**cfg, "protocol_sha256": sha256(CONFIG)},
        output_root=OUTPUT,
    ) as out:
        cache = load_deap_cache()
        if cache.meta["sample_rate"] != cfg["sfreq"]:
            raise ValueError("Unexpected DEAP sample rate")
        index = [cache.meta["channels"].index(ch) for ch in cfg["channels"]]
        features = np.stack(
            [trial_features(cache.x[s, v, index], cfg) for s, v in np.ndindex(cache.y.shape[:2])]
        )
        if not np.isfinite(features).all():
            raise ArithmeticError("Non-finite common-montage features")
        scaler = StandardScaler().fit(features)
        x = scaler.transform(features)
        packaged = {"mean": scaler.mean_, "scale": scaler.scale_}
        n = len(x)
        info = {"development_trials": n, "predictor_features": features.shape[-1], "tasks": {}}
        for task, idx in TASK_TO_INDEX.items():
            y = (cache.y[..., idx] > cfg["deap_threshold"]).ravel().astype(int)
            w, b = fit_trial_logit(x, y, cfg["ridge"], intercept=True)
            packaged[f"{task}_coefficients"] = w
            packaged[f"{task}_intercept"] = np.array(b)
            info["tasks"][task] = {"positives": int(y.sum()), "total": n}
        np.savez_compressed(out / "frozen_probe.npz", **packaged)
        dump(out / "probe_metadata.json", info)


if __name__ == "__main__":
    main()
