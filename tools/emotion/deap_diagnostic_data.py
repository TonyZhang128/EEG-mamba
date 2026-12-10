"""Trial feature banks and keyed prediction tables for DEAP experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from src.tasks.emotion.dataset.deap_features import extract_features


def feature_bank(cache, subjects, kinds, *, seconds=1, include_base=False):
    cfg = yaml.safe_load(Path("configs/emotion/deap.yaml").read_text())["dataset"]
    fs = cfg["sfreq"]
    output = {kind: {} for kind in kinds}
    for s in subjects:
        for t, raw in enumerate(cache.x[s]):
            corrected = correct_trial(raw, fs, cfg["baseline"])
            if include_base:
                base = raw[:, : 3 * fs].reshape(32, 3, fs)
                corrected = np.concatenate(
                    [(base - base.mean(1, keepdims=True)).reshape(32, -1), corrected], axis=1
                )
            for kind in kinds:
                data = extract_features(corrected, kind, fs, cfg["bands_hz"], seconds * fs, fs)
                output[kind][s, t] = data.reshape(len(data), -1)
    return output


def frames(rows, prob, model):
    n, w = prob.shape
    trial = pd.DataFrame(rows)
    trial["model"] = model
    window = trial.loc[trial.index.repeat(w)].reset_index(drop=True)
    window["window_index"] = np.tile(np.arange(w), n)
    window["prob_high"] = prob.ravel()
    trial["prob_high"] = prob.mean(axis=1)
    for frame in (window, trial):
        frame["prediction"] = (frame.prob_high >= 0.5).astype(int)
    return window, trial
