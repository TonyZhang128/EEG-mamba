"""训练入口：按 BP-001 v1.1 跑被试内 5 折交叉验证。

示例：
    uv run --locked python -m src.tasks.emotion.training.run --config configs/emotion/lstm.yaml
    uv run --locked python -m src.tasks.emotion.training.run --config configs/emotion/mamba.yaml --smoke
    uv run --locked python -m src.tasks.emotion.training.run --config configs/emotion/mamba.yaml --workers 8
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.common.evaluation.metrics import aggregate_subject_folds, summarize_subjects
from src.common.utils.device import resolve_device
from src.common.utils.env import collect_env, sha256, snapshot_source
from src.tasks.emotion.dataset.deap import load_deap_cache, make_folds
from src.tasks.emotion.training.loop import train_and_evaluate

logger = logging.getLogger("train")


def _parse_csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _setup_logging(log_path: Path) -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _run_subject(payload: dict) -> dict:
    """Train all selected folds for one subject. Runs in a worker process."""
    num_threads = payload.get("num_threads")
    if num_threads:
        torch.set_num_threads(int(num_threads))

    data_cfg = payload["data"]
    cache = load_deap_cache(data_cfg["cache_dir"])
    subject_id = payload["subject"]
    subject_index = cache.subject_ids.index(subject_id)
    selected_folds = set(payload["folds"])
    device = torch.device(payload["device"])

    folds = make_folds(
        cache,
        subject_index,
        payload["task"],
        n_splits=int(data_cfg["n_splits"]),
        split_seed=int(data_cfg["split_seed"]),
    )
    writer = SummaryWriter(log_dir=str(Path(payload["run_dir"]) / "tensorboards" / subject_id))
    records = []
    try:
        for fold in folds:
            if fold.fold not in selected_folds:
                continue
            fold_seed = payload["seed"] * 100_000 + subject_index * 100 + fold.fold
            result = train_and_evaluate(
                payload["model"], fold, payload["training"], device, fold_seed
            )
            last_epoch = len(result.train_losses) - 1
            for epoch, loss in enumerate(result.train_losses):
                writer.add_scalar(f"fold{fold.fold}/train_loss", loss, epoch)
            writer.add_scalar(f"fold{fold.fold}/test_loss", result.test_loss, last_epoch)
            for name, value in result.metrics.items():
                writer.add_scalar(f"fold{fold.fold}/test_{name}", value, last_epoch)
            records.append(
                {
                    "subject": subject_id,
                    "fold": fold.fold,
                    "fold_seed": fold_seed,
                    "n_train": len(fold.x_train),
                    "n_test": len(fold.x_test),
                    "train_index": fold.train_index.tolist(),
                    "test_index": fold.test_index.tolist(),
                    "test_loss": result.test_loss,
                    "train_loss_final": result.train_losses[-1],
                    "elapsed_sec": result.elapsed_sec,
                    "metrics": result.metrics,
                    "train_losses": result.train_losses,
                }
            )
    finally:
        writer.close()
    return {"subject": subject_id, "records": records}


def _write_subject_result(
    result: dict,
    metrics_file,
    history_file,
    base_record: dict,
) -> list[dict[str, float]]:
    subject_fold_metrics = []
    for record in result["records"]:
        metrics_record = {
            **base_record,
            **{key: value for key, value in record.items() if key != "train_losses"},
            **record["metrics"],
        }
        metrics_file.write(json.dumps(metrics_record, ensure_ascii=False) + "\n")
        history_file.write(
            json.dumps(
                {
                    "subject": record["subject"],
                    "fold": record["fold"],
                    "losses": record["train_losses"],
                }
            )
            + "\n"
        )
        metrics_file.flush()
        history_file.flush()
        subject_fold_metrics.append(record["metrics"])
    return subject_fold_metrics


def _log_result(result: dict, done: int, total_folds: int, elapsed: float, task: str) -> None:
    eta = elapsed / done * (total_folds - done) if done else 0.0
    for record in result["records"]:
        logger.info(
            "[%d/%d] %s %s fold=%d acc=%.4f f1=%.4f auc=%.4f loss=%.4f %.1fs | "
            "elapsed=%.1fs eta=%.1fs",
            done + 1,
            total_folds,
            task,
            record["subject"],
            record["fold"],
            record["metrics"]["accuracy"],
            record["metrics"]["macro_f1"],
            record["metrics"]["roc_auc"],
            record["test_loss"],
            record["elapsed_sec"],
            elapsed,
            eta,
        )
        done += 1


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="2 subjects x 2 folds x 3 epochs")
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--subjects", type=str, default=None, help="e.g. s01,s02")
    parser.add_argument("--folds", type=str, default=None, help="e.g. 0,1")
    parser.add_argument("--seeds", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", help="auto, mps, cuda, cuda:N or cpu")
    parser.add_argument("--workers", type=int, default=1, help="parallel CPU subject workers")
    parser.add_argument(
        "--worker-threads", type=int, default=1, help="torch CPU threads per worker"
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    train_cfg = dict(cfg["training"])
    model_cfg = cfg["model"]

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.smoke:
        args.subjects = "s01,s02"
        args.folds = "0,1"
        args.seeds = "42"
        train_cfg["epochs"] = 3
        args.tag = (args.tag + "_smoke").strip("_")

    try:
        device = resolve_device(args.device or train_cfg.get("device", "auto"))
    except ValueError as exc:
        parser.error(str(exc))
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.workers > 1 and device.type != "cpu":
        parser.error("--workers > 1 requires --device cpu on a GPU host")
    worker_device = str(device)
    train_cfg["device"] = worker_device
    output_root = args.output_root or Path(train_cfg.get("output_root", "runs"))

    cache_dir = Path(data_cfg["cache_dir"])
    cache = load_deap_cache(cache_dir)
    subject_ids = cache.subject_ids
    selected_subjects = _parse_csv(args.subjects) or subject_ids
    unknown = sorted(set(selected_subjects) - set(subject_ids))
    if unknown:
        raise ValueError(f"unknown subjects: {unknown}")

    n_splits = int(data_cfg["n_splits"])
    selected_folds = (
        [int(v) for v in _parse_csv(args.folds)] if args.folds else list(range(n_splits))
    )
    if any(fold < 0 or fold >= n_splits for fold in selected_folds):
        raise ValueError(f"folds out of range 0..{n_splits - 1}")

    tasks = _parse_csv(args.tasks) or list(data_cfg["tasks"])
    seeds = [int(v) for v in _parse_csv(args.seeds)] if args.seeds else list(train_cfg["seeds"])

    workers = min(args.workers, len(selected_subjects))

    data_files = ("X_eeg.npy", "y.npy", "meta.json", "source_sha256.json")
    data_hashes = {
        name: sha256(cache_dir / name) for name in data_files if (cache_dir / name).is_file()
    }
    env = collect_env()
    logger.info("device=%s | workers=%d (%s) | env=%s", device, workers, worker_device, env)
    logger.info(
        "model=%s task(s)=%s subjects=%d folds=%s seeds=%s epochs=%d",
        model_cfg["name"],
        tasks,
        len(selected_subjects),
        selected_folds,
        seeds,
        train_cfg["epochs"],
    )

    for task in tasks:
        for seed in seeds:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id = f"{timestamp}_{model_cfg['name']}_{task}_s{seed}_{uuid.uuid4().hex[:8]}"
            if args.tag:
                run_id += f"_{args.tag}"
            run_dir = output_root / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            _setup_logging(run_dir / "run.log")
            logger.info("Starting %s on %s with %d worker(s)", run_id, device, workers)

            effective_cfg = {
                "run_id": run_id,
                "model": model_cfg,
                "data": data_cfg,
                "training": train_cfg,
                "selected": {
                    "tasks": tasks,
                    "subjects": selected_subjects,
                    "folds": selected_folds,
                    "seeds": seeds,
                },
                "runtime": {
                    "requested_device": str(device),
                    "worker_device": worker_device,
                    "workers": workers,
                },
            }
            (run_dir / "config.yaml").write_bytes(args.config.read_bytes())
            _write_json(run_dir / "config.json", effective_cfg)
            _write_json(run_dir / "env.json", env)
            _write_json(
                run_dir / "data.json",
                {"resolved_cache_dir": str(cache_dir.resolve()), "cache_sha256": data_hashes},
            )
            snapshot_source(run_dir / "source.tar.gz")

            base_record = {
                "run_id": run_id,
                "model": model_cfg["name"],
                "task": task,
                "seed": seed,
            }
            per_subject: dict[str, dict[str, float]] = {}
            started = time.perf_counter()
            total_folds = len(selected_subjects) * len(selected_folds)
            done = 0

            payload_common = {
                "model": model_cfg,
                "training": train_cfg,
                "data": data_cfg,
                "task": task,
                "seed": seed,
                "folds": selected_folds,
                "device": worker_device,
                "num_threads": args.worker_threads if workers > 1 else None,
                "run_dir": str(run_dir),
            }
            payloads = [
                {**payload_common, "subject": subject_id} for subject_id in selected_subjects
            ]

            executor = None
            with (
                (run_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file,
                (run_dir / "history.jsonl").open("w", encoding="utf-8") as history_file,
            ):
                if workers == 1:
                    iterator = (_run_subject(payload) for payload in payloads)
                else:
                    context = multiprocessing.get_context("spawn")
                    executor = ProcessPoolExecutor(max_workers=workers, mp_context=context)
                    futures = [executor.submit(_run_subject, payload) for payload in payloads]
                    iterator = (future.result() for future in as_completed(futures))

                try:
                    for result in iterator:
                        metrics = _write_subject_result(
                            result, metrics_file, history_file, base_record
                        )
                        per_subject[result["subject"]] = aggregate_subject_folds(metrics)
                        _log_result(
                            result,
                            done,
                            total_folds,
                            time.perf_counter() - started,
                            task,
                        )
                        done += len(metrics)
                except (Exception, KeyboardInterrupt):
                    logger.exception("Run failed: %s", run_id)
                    raise
                finally:
                    if executor is not None:
                        executor.shutdown(wait=True, cancel_futures=True)

            summary = {
                "run_id": run_id,
                "model": model_cfg["name"],
                "task": task,
                "seed": seed,
                "device": worker_device,
                "workers": workers,
                "epochs": int(train_cfg["epochs"]),
                "subjects": selected_subjects,
                "folds": selected_folds,
                "metrics": summarize_subjects(per_subject),
                "per_subject": per_subject,
                "total_elapsed_sec": time.perf_counter() - started,
            }
            _write_json(run_dir / "summary.json", summary)
            logger.info(
                "%s | %s | macro_f1=%.4f±%.4f | accuracy=%.4f±%.4f | auc=%.4f±%.4f",
                run_id,
                task,
                summary["metrics"]["macro_f1"]["mean"],
                summary["metrics"]["macro_f1"]["std"],
                summary["metrics"]["accuracy"]["mean"],
                summary["metrics"]["accuracy"]["std"],
                summary["metrics"]["roc_auc"]["mean"],
                summary["metrics"]["roc_auc"]["std"],
            )
            logger.info("finished %s in %.1fs", run_id, summary["total_elapsed_sec"])


if __name__ == "__main__":
    main()
