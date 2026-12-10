"""Compare DEAP baseline correction under the locked EXP-005 design."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from src.tasks.emotion.dataset.deap_features import extract_features
from tools.emotion.deap_conditional_eeg import BENCHMARK, CONFIG, predict, summarize
from tools.emotion.deap_diagnostic_run import dump, load, recording

MODES = ("dc_mean", "libeer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", type=Path, required=True)
    args = parser.parse_args()
    reference = args.reference_run
    names = ("splits.json", "quartet_predictions.csv.gz")
    hashes = {name: sha256(reference / name) for name in names}
    manifest = load(reference / "sha256.json")
    if load(reference / "status.json")["status"] != "completed" or any(
        value != manifest[name] for name, value in hashes.items()
    ):
        raise ValueError("The EXP-005 reference must be completed and match its manifest")

    cfg = yaml.safe_load(CONFIG.read_text())
    dataset = yaml.safe_load(BENCHMARK.read_text())["dataset"]
    params = {
        **cfg,
        "device": "cpu",
        "baseline_modes": MODES,
        "conditional_config_sha256": sha256(CONFIG),
        "benchmark_config_sha256": sha256(BENCHMARK),
        "reference_run": reference.name,
        "reference_sha256": hashes,
        "minimum_gain": 0.02,
    }
    with recording("deap-baseline-ablation", params, output_root=Path("runs/exp-033")) as out:
        cache = load_deap_cache()
        subjects, videos = cache.y.shape[:2]
        sfreq = dataset["sfreq"]
        features = np.empty(
            (2, subjects, videos, len(cache.meta["channels"]) * len(dataset["bands_hz"]))
        )
        for mode_index, mode in enumerate(MODES):
            for s, trials in enumerate(cache.x):
                for v, trial in enumerate(trials):
                    eeg = correct_trial(trial, sfreq, mode)
                    de = extract_features(eeg, "de", sfreq, dataset["bands_hz"], sfreq, sfreq)
                    features[mode_index, s, v] = de.reshape(len(de), -1).mean(0, dtype=np.float64)
        if not np.isfinite(features).all():
            raise ValueError("Non-finite DE features")
        rows = predict(features, (cache.y > 5).astype(int), cfg, out, feature_names=MODES)
        if load(out / "splits.json") != load(reference / "splits.json"):
            raise ValueError("The reconstructed outer splits differ from EXP-005")
        archived = pd.read_csv(reference / "quartet_predictions.csv.gz")
        keys = ["task", "cell", "main_diagonal", "s0", "s1", "v0", "v1"]
        pd.testing.assert_frame_equal(rows[keys], archived[keys], check_dtype=False)
        columns = [f"libeer_{objective}" for objective in ("pointwise", "conditional")]
        original = archived[["de_full_pointwise", "de_full_conditional"]].to_numpy()
        recreated = rows[columns].to_numpy()
        if (
            not np.isfinite(
                rows[
                    [
                        f"{mode}_{objective}"
                        for mode in MODES
                        for objective in ("pointwise", "conditional")
                    ]
                ]
            )
            .all()
            .all()
        ):
            raise ValueError("Non-finite quartet logits")
        dump(
            out / "reference_check.json",
            {
                "matched_quartets": len(rows),
                "libeer_logit_max_abs_difference": float(np.abs(recreated - original).max()),
            },
        )
        rows.to_csv(out / "quartet_predictions.csv.gz", index=False)
        summarize(rows, subjects, videos, cfg, out, feature_names=MODES, compare_features=True)
        scored = pd.read_csv(out / "summary.csv")
        paired = scored[scored.model == "dc_mean_minus_libeer_conditional"].copy()
        paired["passes_gate"] = (paired.mean_log_gain >= params["minimum_gain"]) & (
            paired.lo975 > 0
        )
        paired.to_csv(out / "primary.csv", index=False)
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
