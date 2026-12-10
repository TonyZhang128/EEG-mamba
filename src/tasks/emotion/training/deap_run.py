"""Run the configured DEAP Benchmark and write reproducible run artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import multiprocessing
import os
import sys
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from functools import partial
from importlib.metadata import version
from itertools import islice, product
from pathlib import Path

import numpy as np
import torch
import yaml

from src.common.utils.device import resolve_device
from src.common.utils.env import collect_env, sha256, snapshot_source
from src.common.utils.seed import set_seed
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.dataset.deap_benchmark import (
    INPUTS,
    PARTITIONS,
    TrialWindowDataset,
    classify,
    make_splits,
)
from src.tasks.emotion.evaluation.deap_metrics import binary_metrics, describe
from src.tasks.emotion.models.deap_baselines import FEATURE_MODELS, RAW_MODELS, build_baseline
from src.tasks.emotion.training.deap_loop import fit_candidate, predict

logger = logging.getLogger(__name__)
PROTOCOL = "BP-001-v2.2"
MATMUL_PRECISIONS = {"highest", "high", "medium"}
_matmul_precision = os.environ.get("EEG_MATMUL_PRECISION", "highest")
if _matmul_precision not in MATMUL_PRECISIONS:
    raise ValueError(
        f"EEG_MATMUL_PRECISION must be one of {sorted(MATMUL_PRECISIONS)}, "
        f"got {_matmul_precision!r}"
    )
torch.set_float32_matmul_precision(_matmul_precision)


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_data(cache, data: dict, smoke: bool) -> None:
    sfreq = data["sfreq"]
    if (data["name"], data["channels"], sfreq) != ("DEAP", "eeg32", 128):
        raise ValueError("Expected DEAP 32-channel EEG at 128 Hz")
    if (
        cache.x.shape[1:] != (40, 32, 8064)
        or cache.meta["sample_rate"] != sfreq
        or cache.y.shape != (*cache.x.shape[:2], 4)
        or len(cache.subject_ids) != cache.x.shape[0]
        or len(cache.meta["channels"]) != 32
    ):
        raise ValueError("Unexpected DEAP preprocessed cache shape or metadata")
    if not smoke and cache.subject_ids != [f"s{i:02d}" for i in range(1, 33)]:
        raise ValueError("Formal BP-001 v2.0 requires all 32 ordered DEAP subjects")
    size = [data[k] * sfreq for k in ("window_seconds", "stride_seconds")]
    if not (2 <= size[0] <= 60 * sfreq and 1 <= size[1] <= size[0]) or any(
        n != round(n) for n in size
    ):
        raise ValueError(
            "Window and stride must resolve to whole samples with 0 < stride <= length"
        )
    if not all(0 < low < high < sfreq / 2 for low, high in data["bands_hz"]):
        raise ValueError("Frequency bands must be strictly inside Nyquist")


def candidate_configs(
    config: dict, experiment: dict, variant: str, smoke: bool, device_override: str | None
) -> dict:
    choices = {"baseline": {}, **experiment.get("candidates", {})}
    if variant != "tuned":
        choices = {variant: choices[variant]}
    else:
        choices = {name: choices[name] for name in ("baseline", "regularized")}
    candidates = {}
    for name, overrides in choices.items():
        training = {**config["training"], **experiment.get("training", {})}
        if overrides.get("stability"):
            training.update(config["stability"])
        training.update(overrides.get("training", {}))
        if smoke:
            training.update(epochs=config["smoke"]["epochs"], threads=config["smoke"]["threads"])
        training["device"] = str(resolve_device(device_override or training["device"]))
        candidates[name] = {
            "training": training,
            "params": {**experiment["params"], **overrides.get("params", {})},
        }
    return candidates


def run_one(
    out: Path, cfg: dict, cache, data_hashes: dict, argv: list[str], data_source: dict
) -> None:
    experiment = cfg["experiment"]
    protocol, task, seed = cfg["protocol"], cfg["task"], cfg["seed"]
    data = cfg["dataset"]
    kind, model_name = cfg["input"], cfg["model"]
    candidates = cfg["candidates"]
    trial_labels = classify(cache, task, data["bounds"])
    splits = list(make_splits(trial_labels, protocol, seed, smoke=cfg["smoke"]))
    subjects = cache.subject_ids
    cfg["channel_names"] = cache.meta["channels"]
    cfg["n_outputs"] = 2
    cfg["matmul_precision"] = torch.get_float32_matmul_precision()
    cfg["run_id"] = out.name
    write_json(out / "config.json", cfg)
    write_json(
        out / "env.json",
        {
            **collect_env(),
            "packages": {
                p: version(p) for p in ("braindecode", "scipy", "scikit-learn", "torchaudio")
            },
            "argv": argv,
        },
    )
    write_json(
        out / "data.json",
        {**data_source, "cache_sha256": data_hashes, "label_encoding": data["bounds"]},
    )
    snapshot_source(out / "source.tar.gz")
    manifest = {
        subjects[subject] if subject is not None else "cohort": {
            partition: [
                {"subject": subjects[s], "trial_index": t, "label": int(trial_labels[s, t])}
                for s, t in split[partition]
            ]
            for partition in PARTITIONS
        }
        for subject, split in splits
    }
    write_json(out / "splits.json", manifest)
    all_trials, all_windows, all_histories = [], [], []
    start = time.monotonic()

    for subject, split in splits:
        unit = subjects[subject] if subject is not None else "cohort"
        train = TrialWindowDataset(cache, trial_labels, split["train"], data, kind)
        va = TrialWindowDataset(cache, trial_labels, split["validation"], data, kind)
        if len(np.unique(train.labels)) != 2:
            raise ValueError(f"Training partition for {unit} lacks a class")
        stats = train.fit()
        train.normalize(stats)
        va.normalize(stats)
        unit_dir = out / unit
        unit_dir.mkdir()
        np.savez(unit_dir / "standardizer.npz", mean=stats[0], std=stats[1])
        best_score = (-float("inf"), -float("inf"))
        validation_scores = {}
        for name, candidate in candidates.items():
            training = candidate["training"]
            device = torch.device(training["device"])
            torch.set_num_threads(training["threads"])
            set_seed(seed)
            model = build_baseline(
                model_name,
                kind,
                train.shape,
                data["sfreq"],
                cfg["channel_names"],
                candidate["params"],
            )
            fit_start = time.monotonic()
            score, checkpoint, history = fit_candidate(model, train, va, training, device, seed)
            rows = [{"unit": unit, "candidate": name, **row} for row in history]
            write_csv(unit_dir / f"history_{name}.csv", rows)
            all_histories.extend(rows)
            n_params = sum(p.numel() for p in model.parameters())
            validation_scores[name] = {
                "trial_macro_f1": score[0],
                "window_loss": -score[1],
                "epoch": checkpoint["epoch"],
                "n_parameters": n_params,
                "fit_elapsed_sec": time.monotonic() - fit_start,
            }
            logger.info(
                "%s %s trained %s on %s | epochs=%d selected=%d val_F1=%.4f",
                out.name,
                unit,
                name,
                device,
                len(history),
                checkpoint["epoch"],
                score[0],
            )
            if score > best_score:
                best_score = score
                selected = name
                best = checkpoint
            del model
        training = candidates[selected]["training"]
        device = torch.device(training["device"])
        torch.set_num_threads(training["threads"])
        model = build_baseline(
            model_name,
            kind,
            train.shape,
            data["sfreq"],
            cfg["channel_names"],
            candidates[selected]["params"],
        ).to(device)
        model.load_state_dict(best["model_state_dict"])
        torch.save({"candidate": selected, **best}, unit_dir / "model.pt")
        write_json(
            unit_dir / "selection.json",
            {
                "selected": selected,
                "input_shape": list(train.shape),
                "candidates": validation_scores,
            },
        )
        test = TrialWindowDataset(cache, trial_labels, split["test"], data, kind)
        test.normalize(stats)
        metrics, rows, probabilities = predict(model, test, training["batch_size"], device)
        for row in rows:
            s, t = test.trials[row["trial_index"]]
            all_windows.append({**row, "subject": subjects[s], "trial_index": t})
        all_trials.extend(
            {
                "subject": subjects[s],
                "trial_index": t,
                "label": int(trial_labels[s, t]),
                "prob_high": float(prob),
                "prediction": int(prob >= 0.5),
            }
            for (s, t), prob in zip(test.trials, probabilities)
        )
        write_json(unit_dir / "test_metrics.json", metrics)
        logger.info(
            "%s %s tested | trials=%d F1=%.4f",
            out.name,
            unit,
            len(test.trials),
            metrics["macro_f1"],
        )

    per_subject = {}
    for subject_id in sorted({row["subject"] for row in all_trials}):
        rows = [r for r in all_trials if r["subject"] == subject_id]
        per_subject[subject_id] = binary_metrics(
            np.array([r["label"] for r in rows]), np.array([r["prob_high"] for r in rows])
        )
    pooled = binary_metrics(
        np.array([r["label"] for r in all_trials]), np.array([r["prob_high"] for r in all_trials])
    )
    write_csv(out / "window_predictions.csv", all_windows)
    write_csv(out / "trial_predictions.csv", all_trials)
    write_csv(out / "history.csv", all_histories)
    summary = {
        "status": "completed",
        "run_id": out.name,
        "protocol_version": cfg["protocol_version"],
        "protocol": protocol,
        "task": task,
        "seed": seed,
        "experiment": experiment,
        "model": model_name,
        "input": kind,
        "variant": cfg["variant"],
        "smoke": cfg["smoke"],
        "split_sha256": sha256(out / "splits.json"),
        "data_sha256": data_hashes,
        "per_subject": per_subject,
        "subjects_macro": describe(list(per_subject.values())),
        "pooled_trials": pooled,
        "elapsed_sec": time.monotonic() - start,
    }
    from src.tasks.emotion.evaluation.deap_plots import plot_run

    plot_run(out / "figures", summary, all_histories)
    write_json(out / "summary.json", summary)


def _execute_run(
    cfg: dict,
    output_root: Path,
    config_bytes: bytes,
    data_hashes: dict,
    data_source: dict,
    argv: list,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    mode = "smoke" if cfg["smoke"] else "formal"
    run_id = (
        f"{stamp}_{cfg['experiment']}_{cfg['protocol']}_{cfg['task']}_s{cfg['seed']}_"
        f"{cfg['variant']}_{mode}_{uuid.uuid4().hex[:8]}"
    )
    out = output_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(out / "run.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("Starting %s", run_id)
        (out / "config.yaml").write_bytes(config_bytes)
        cache = load_deap_cache(cfg["dataset"]["cache_dir"])
        run_one(out, cfg, cache, data_hashes, argv, data_source)
        logger.info("Completed %s", run_id)
    except (Exception, KeyboardInterrupt):
        logger.exception("Run failed: %s", run_id)
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/emotion/deap.yaml"))
    parser.add_argument(
        "--experiment", nargs="+", required=True, help="Names from the config, or all"
    )
    parser.add_argument("--protocol", nargs="+")
    parser.add_argument("--task", nargs="+")
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--device", help="auto, mps, cuda, cuda:N or cpu")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent independent Runs")
    parser.add_argument(
        "--variant", default="baseline", help="baseline, tuned or a named candidate"
    )
    parser.add_argument("--output-root", type=Path, default=Path("runs"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    config_bytes = args.config.read_bytes()
    config = yaml.safe_load(config_bytes)
    if config["protocol_version"] != PROTOCOL:
        parser.error(f"This runner requires {PROTOCOL}")
    data = dict(config["dataset"])
    if args.smoke:
        data["max_windows_per_trial"] = config["smoke"]["max_windows_per_trial"]
    names = list(config["experiments"]) if args.experiment == ["all"] else args.experiment
    jobs = []
    for name in names:
        exp = config["experiments"][name]
        model, kind = exp["model"], exp["input"]
        if kind not in INPUTS or model not in (RAW_MODELS if kind == "raw" else FEATURE_MODELS):
            parser.error(f"Incompatible model and input: {model}/{kind}")
        try:
            candidates = candidate_configs(config, exp, args.variant, args.smoke, args.device)
        except ValueError as exc:
            parser.error(str(exc))
        jobs.append((name, model, kind, candidates, {**data, **exp.get("data", {})}))
    protocols, tasks = args.protocol or config["protocols"], args.task or config["tasks"]
    seeds = args.seed or (config["seeds"][:1] if args.smoke else config["seeds"])
    if set(protocols) - set(config["protocols"]) or set(tasks) - set(config["tasks"]):
        parser.error("Select a protocol and task from the configuration")
    if not all(len(values) == len(set(values)) for values in (names, protocols, tasks, seeds)):
        parser.error("Duplicate experiment, protocol, task or seed")
    if any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("Seeds must be in [0, 2**32)")
    cache_dir = Path(data["cache_dir"])
    cache = load_deap_cache(cache_dir)
    validate_data(cache, data, args.smoke)
    for _, _, _, _, exp_data in jobs:
        validate_data(cache, exp_data, args.smoke)
    source_names = ("X_eeg.npy", "y.npy", "meta.json", "source_sha256.json")
    data_hashes = {path: sha256(cache_dir / path) for path in source_names}
    data_source = {
        "resolved_cache_dir": str(cache_dir.resolve()),
        "metadata": cache.meta,
        "source_files_sha256": json.loads((cache_dir / "source_sha256.json").read_text()),
    }
    entry_hash = hashlib.sha256(config_bytes).hexdigest()
    run_configs = (
        {
            "protocol_version": PROTOCOL,
            "protocol": protocol,
            "task": task,
            "seed": seed,
            "dataset": exp_data,
            "experiment": name,
            "model": model,
            "input": kind,
            "variant": args.variant,
            "smoke": args.smoke,
            "candidates": candidates,
            "config_path": str(args.config),
            "config_sha256": entry_hash,
        }
        for (name, model, kind, candidates, exp_data), protocol, task, seed in product(
            jobs, protocols, tasks, seeds
        )
    )
    execute = partial(
        _execute_run,
        output_root=args.output_root,
        config_bytes=config_bytes,
        data_hashes=data_hashes,
        data_source=data_source,
        argv=sys.argv,
    )
    worker_count = min(args.jobs, len(jobs) * len(protocols) * len(tasks) * len(seeds))
    if worker_count <= 1:
        for cfg in run_configs:
            execute(cfg)
        return

    # Each process owns its CUDA context, random seeds and Run directory.
    with ProcessPoolExecutor(
        max_workers=worker_count, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        pending = {executor.submit(execute, cfg) for cfg in islice(run_configs, worker_count)}
        while pending:
            completed, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                future.result()
            pending.update(
                executor.submit(execute, cfg) for cfg in islice(run_configs, len(completed))
            )


if __name__ == "__main__":
    main()
