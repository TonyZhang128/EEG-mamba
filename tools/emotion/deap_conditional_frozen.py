"""Compare published and random frozen EEGMamba embeddings on EXP-005."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.common.models.eegmamba import EEGMambaClassifier
from src.common.utils.device import resolve_device
from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import correct_trial
from tools.emotion.deap_conditional_eeg import CONFIG, OUTPUT, predict, summarize
from tools.emotion.deap_diagnostic_run import dump, recording

CHECKPOINT = Path("data/pretrained/eegmamba/pretrained_EEGMamba.pth")
FEATURE_NAMES = ("eegmamba_pretrained", "eegmamba_random")
RANDOM_SEED = 20261205
BATCH_SIZE = 8


def encode(cache, subjects, videos, device, checkpoint):
    torch.manual_seed(RANDOM_SEED)
    model = (
        EEGMambaClassifier(
            n_chans=32, n_outputs=2, n_times=7680, sfreq=128, checkpoint=checkpoint, frozen=True
        )
        .eval()
        .to(device)
    )
    waves = cache.x[:subjects, :videos]
    parts = []
    indices = list(np.ndindex(subjects, videos))
    with torch.inference_mode():
        for i in range(0, len(indices), BATCH_SIZE):
            x = np.stack(
                [correct_trial(waves[s, v], 128, "libeer") for s, v in indices[i : i + BATCH_SIZE]]
            )
            x = (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), 1e-6)
            u = torch.from_numpy(x).to(device, dtype=torch.float32)
            u = F.interpolate(u, size=model.target_times, mode="linear", align_corners=False)
            patches = u.reshape(len(x), 32, model.n_patches, model.patch_size)
            parts.append(model.backbone(patches).mean(dim=(1, 2)).cpu().numpy())
    features = np.concatenate(parts).reshape(subjects, videos, -1)
    if not np.isfinite(features).all():
        raise ArithmeticError("Non-finite frozen embeddings")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Only encode 16 trials for timing")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)
    cache = load_deap_cache()
    subjects, videos = (2, 8) if args.smoke else cache.y.shape[:2]
    cfg = yaml.safe_load(CONFIG.read_text())
    meta = {
        **cfg,
        "checkpoint_sha256": sha256(CHECKPOINT),
        "config_sha256": sha256(CONFIG),
        "device": str(device),
        "smoke": args.smoke,
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "subjects": subjects,
        "videos": videos,
    }
    with recording("conditional-frozen", meta, output_root=OUTPUT) as out:
        timing = {}
        features = []
        for name, checkpoint in zip(FEATURE_NAMES, (CHECKPOINT, None), strict=True):
            start = perf_counter()
            features.append(encode(cache, subjects, videos, device, checkpoint))
            timing[name] = perf_counter() - start
        dump(out / "encode_seconds.json", timing)
        np.savez_compressed(out / "embeddings.npz", **dict(zip(FEATURE_NAMES, features)))
        if not args.smoke:
            labels = (cache.y > 5).astype(int)
            prediction = predict(features, labels, cfg, out, feature_names=FEATURE_NAMES)
            prediction.to_csv(out / "quartet_predictions.csv.gz", index=False)
            summarize(
                prediction,
                subjects,
                videos,
                cfg,
                out,
                feature_names=FEATURE_NAMES,
                compare_features=True,
            )


if __name__ == "__main__":
    main()
