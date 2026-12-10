"""Command-line control plane for the single-node GPU scheduler."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

from src.common.scheduler import artifacts, policy
from src.common.scheduler.config import SchedulerConfig, load_config
from src.common.scheduler.executor import Executor
from src.common.scheduler.models import Job, JobSpec
from src.common.scheduler.store import Store

logger = logging.getLogger(__name__)


def _json(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str, sort_keys=True))


def _load(args: argparse.Namespace) -> tuple[SchedulerConfig, Store]:
    config = load_config(args.config)
    state_dir = Path(args.state_dir) if args.state_dir else config.state_dir
    if not state_dir.is_absolute():
        state_dir = Path.cwd() / state_dir
    return config, Store(state_dir / "scheduler.sqlite3")


def _elapsed(job: Job) -> float | None:
    if job.started_at is None:
        return None
    end = job.finished_at if job.finished_at is not None else time.time()
    return end - job.started_at


def _command(args: list[str]) -> list[str]:
    return args[1:] if args and args[0] == "--" else args


def _parse_env(items: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        env[key] = value
    return env


def _validate_submit(args: argparse.Namespace, config: SchedulerConfig) -> None:
    if args.gpu_count < 0:
        raise ValueError("--gpu-count cannot be negative")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be at least 1")
    if args.walltime < 1:
        raise ValueError("--walltime must be at least 1 second")
    if args.gpu_count > 0 and args.gpu_mem_mb <= 0:
        raise ValueError("--gpu-mem-mb must be positive when --gpu-count > 0")
    if args.cpu_threads > config.resources.cpu_cores:
        raise ValueError(
            f"--cpu-threads {args.cpu_threads} exceeds configured "
            f"cpu_cores {config.resources.cpu_cores}"
        )
    if args.gpu_count > 0:
        fitting = [
            gpu
            for gpu in config.resources.gpus
            if gpu.memory_mb - config.memory_headroom_mb >= args.gpu_mem_mb
        ]
        if args.gpu_count > len(fitting):
            raise ValueError(
                f"no placement for {args.gpu_count} GPU(s) with {args.gpu_mem_mb} MB each "
                f"after {config.memory_headroom_mb} MB headroom"
            )


def cmd_submit(args: argparse.Namespace) -> int:
    config, store = _load(args)
    command = _command(args.cmd)
    if not command:
        raise SystemExit("submit requires a command after --")
    _validate_submit(args, config)
    spec = JobSpec(
        name=args.name,
        command=tuple(command),
        cpu_threads=args.cpu_threads,
        walltime_sec=args.walltime,
        gpu_count=args.gpu_count,
        gpu_mem_mb=args.gpu_mem_mb,
        priority=args.priority,
        batch=args.batch,
        cwd=str(args.cwd.resolve()) if args.cwd else None,
        env=_parse_env(args.env),
        artifact_dir=str(args.artifact_dir) if args.artifact_dir else None,
    )
    job = store.submit(spec)
    if args.json:
        _json(_job_payload(job))
    else:
        print(job.id)
    return 0


def _job_payload(job: Job) -> dict:
    return {
        "id": job.id,
        "name": job.spec.name,
        "batch": job.spec.batch,
        "state": job.state,
        "reason": job.reason,
        "command": list(job.spec.command),
        "cwd": job.spec.cwd,
        "gpu_count": job.spec.gpu_count,
        "gpu_mem_mb": job.spec.gpu_mem_mb,
        "cpu_threads": job.spec.cpu_threads,
        "walltime_sec": job.spec.walltime_sec,
        "priority": job.spec.priority,
        "attempts": job.attempts,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "pid": job.pid,
        "gpu_ids": list(job.gpu_ids),
        "cpu_cores": list(job.cpu_cores),
        "exit_code": job.exit_code,
        "job_dir": job.job_dir,
        "metrics": job.metrics,
    }


def cmd_status(args: argparse.Namespace) -> int:
    _, store = _load(args)
    if args.job_id:
        job = store.get(args.job_id)
        if job is None:
            raise SystemExit(f"unknown job: {args.job_id}")
        payload = _job_payload(job)
        payload["events"] = store.events(job.id)
        if args.json:
            _json(payload)
        else:
            _print_job(payload)
        return 0

    jobs = store.list_jobs(states=args.state, batch=args.batch, limit=args.limit)
    if args.json:
        _json([_job_payload(job) for job in jobs])
        return 0
    if not jobs:
        print("no jobs")
        return 0
    print(f"{'ID':15} {'STATE':10} {'NAME':28} {'BATCH':12} {'GPU':8} {'CPU':4} {'ELAPSED':>9}")
    for job in jobs:
        elapsed = _elapsed(job)
        print(
            f"{job.id:15} {job.state:10} {job.spec.name[:28]:28} {job.spec.batch[:12]:12} "
            f"{','.join(job.gpu_ids) or '-':8} {job.spec.cpu_threads:<4} "
            f"{(f'{elapsed:.0f}s' if elapsed is not None else '-'):>9}"
        )
    return 0


def _print_job(payload: dict) -> None:
    for key in (
        "id",
        "name",
        "batch",
        "state",
        "reason",
        "command",
        "gpu_count",
        "gpu_mem_mb",
        "gpu_ids",
        "cpu_threads",
        "cpu_cores",
        "walltime_sec",
        "priority",
        "attempts",
        "pid",
        "exit_code",
    ):
        print(f"{key:14} {payload.get(key)}")
    if payload.get("metrics"):
        print(f"{'metrics':14} {json.dumps(payload['metrics'], ensure_ascii=False)}")


def _acquire_lock(state_dir: Path):
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "scheduler.lock"
    handle = lock_path.open("w", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except BlockingIOError:
        handle.close()
        raise SystemExit("another scheduler process holds the state lock")
    return handle


def _launch(store: Store, config: SchedulerConfig, executor: Executor) -> int:
    queued = store.queued_jobs()
    active = store.active_jobs()
    decisions = policy.plan(
        queued, config.resources, active, config.memory_headroom_mb
    )
    for job, placement in decisions:
        try:
            executor.start(job, placement)
        except Exception as exc:  # keep the queue alive on a bad command
            logger.exception("failed to launch %s", job.id)
            store.finish_job(job.id, "failed", exit_code=None, reason=f"launch failed: {exc}")
    return len(decisions)


def cmd_run(args: argparse.Namespace) -> int:
    config, store = _load(args)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    lock = _acquire_lock(Path(store.path).parent)
    try:
        if (config.mps.enabled or any(gpu.mps for gpu in config.resources.gpus)) and not _mps_server_running():
            logger.warning(
                "MPS is configured but nvidia-cuda-mps-server is not running; "
                "GPU sharing may fall back to serialization"
            )
        recovered = store.recover()
        if recovered:
            logger.info("recovered state: %s", recovered)
        executor = Executor(store, config)
        while True:
            executor.tick()
            launched = _launch(store, config, executor)
            if args.drain:
                active = store.active_jobs()
                queued = store.queued_jobs()
                if not active and not queued:
                    return 0
                if not active and queued and launched == 0:
                    print(
                        "queued jobs cannot be placed with current resources",
                        file=sys.stderr,
                    )
                    return 2
            time.sleep(config.poll_seconds)
    except KeyboardInterrupt:
        print("scheduler stopped; running children are left in place", file=sys.stderr)
        return 130
    finally:
        lock.close()
        store.close()


def _signal_job(job: Job, sig: signal.Signals) -> None:
    if job.pid is None:
        return
    try:
        os.killpg(os.getpgid(job.pid), sig)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(job.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


def cmd_cancel(args: argparse.Namespace) -> int:
    _, store = _load(args)
    job = store.request_cancel(args.job_id)
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    if job.state in {"canceling", "preempting"}:
        _signal_job(job, signal.SIGTERM)
    print(f"{job.id} {job.state}")
    return 0


def cmd_retry(args: argparse.Namespace) -> int:
    _, store = _load(args)
    try:
        job = store.retry(args.job_id)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    print(f"{job.id} {job.state}")
    return 0


def cmd_preempt(args: argparse.Namespace) -> int:
    _, store = _load(args)
    job = store.preempt_job(args.job_id)
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    if job.state == "preempting":
        _signal_job(job, signal.SIGTERM)
    print(f"{job.id} {job.state}")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    _, store = _load(args)
    job = store.get(args.job_id)
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    attempt_dir = job.attempt_dir
    found = False
    for name in ("stdout.log", "stderr.log"):
        path = attempt_dir / name
        if not path.exists():
            continue
        found = True
        print(f"== {path} ==")
        lines = deque(path.read_text(encoding="utf-8", errors="replace").splitlines(), maxlen=args.tail)
        print("\n".join(lines))
    if not found:
        print(f"no logs under {attempt_dir}")
        return 1
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    _, store = _load(args)
    stats = store.stats(batch=args.batch)
    if args.json:
        _json(stats)
    else:
        for key, value in stats.items():
            print(f"{key:26} {value}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    _, store = _load(args)
    jobs = [job for job in store.list_jobs(batch=args.batch) if job.metrics]
    rows = []
    groups: dict[str, list[dict]] = {}
    for job in jobs:
        metrics = job.metrics
        row = {
            "id": job.id,
            "name": job.spec.name,
            "state": job.state,
            "walltime_sec": job.spec.walltime_sec,
            "actual_sec": metrics.get("actual_sec"),
            "peak_memory_mb": metrics.get("peak_memory_mb"),
            "avg_gpu_util_pct": metrics.get("avg_gpu_util_pct"),
            "max_gpu_util_pct": metrics.get("max_gpu_util_pct"),
            "avg_sm_active_ratio": metrics.get("avg_sm_active_ratio"),
            "max_sm_active_ratio": metrics.get("max_sm_active_ratio"),
            "avg_memory_bw_ratio": metrics.get("avg_memory_bw_ratio"),
            "max_memory_bw_ratio": metrics.get("max_memory_bw_ratio"),
        }
        rows.append(row)
        groups.setdefault(job.spec.name, []).append(row)

    def mean(values: list[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        return sum(present) / len(present) if present else None

    by_name = {
        name: {
            "runs": len(items),
            "avg_actual_sec": mean([item["actual_sec"] for item in items]),
            "max_peak_memory_mb": max(
                (item["peak_memory_mb"] for item in items if item["peak_memory_mb"] is not None),
                default=None,
            ),
            "avg_sm_active_ratio": mean([item["avg_sm_active_ratio"] for item in items]),
            "avg_memory_bw_ratio": mean([item["avg_memory_bw_ratio"] for item in items]),
        }
        for name, items in groups.items()
    }
    payload = {"batch": args.batch, "jobs": rows, "by_name": by_name}
    if args.json:
        _json(payload)
        return 0
    if not rows:
        print("no job metrics yet")
        return 0
    print(
        f"{'NAME':28} {'RUNS':>4} {'AVG_SEC':>9} {'PEAK_MB':>9} "
        f"{'SM_ACT':>7} {'MEM_BW':>7}"
    )
    for name, item in sorted(by_name.items()):
        print(
            f"{name[:28]:28} {item['runs']:>4} "
            f"{(item['avg_actual_sec'] or 0):>9.1f} "
            f"{(item['max_peak_memory_mb'] or 0):>9.0f} "
            f"{(item['avg_sm_active_ratio'] or 0):>7.3f} "
            f"{(item['avg_memory_bw_ratio'] or 0):>7.3f}"
        )
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    _, store = _load(args)
    job = store.get(args.job_id)
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    manifest = job.attempt_dir / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"no manifest yet for {job.id}")
    payload = artifacts.load_manifest(manifest)
    if args.output:
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(args.output)
    else:
        _json(payload)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    result = artifacts.verify_manifest(args.manifest, args.root)
    if args.json:
        _json(result)
    else:
        print(f"ok={result['ok']} checked={result['checked']}")
        if result["missing"]:
            print("missing:", *result["missing"], sep="\n  ")
        if result["mismatched"]:
            print("mismatched:", *result["mismatched"], sep="\n  ")
    return 0 if result["ok"] else 1


def _mps_server_running() -> bool:
    if shutil.which("pgrep") is None:
        return False
    try:
        return (
            subprocess.run(
                ["pgrep", "-f", "nvidia-cuda-mps-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def cmd_doctor(args: argparse.Namespace) -> int:
    config, store = _load(args)
    payload = {
        "state_dir": str(Path(store.path).parent),
        "cpu_cores": config.resources.cpu_cores,
        "cpu_affinity_supported": hasattr(os, "sched_setaffinity"),
        "memory_headroom_mb": config.memory_headroom_mb,
        "gpus": [asdict(gpu) for gpu in config.resources.gpus],
        "mps": asdict(config.mps),
        "telemetry": asdict(config.telemetry),
        "tools": {
            "nvidia-smi": shutil.which("nvidia-smi") is not None,
            "dcgmi": shutil.which("dcgmi") is not None,
            "mps_server": _mps_server_running(),
        },
    }
    _json(payload)
    return 0


def cmd_metrics(args: argparse.Namespace) -> int:
    _, store = _load(args)
    job = store.get(args.job_id)
    if job is None:
        raise SystemExit(f"unknown job: {args.job_id}")
    _json(job.metrics)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.common.scheduler",
        description="Single-node GPU job scheduler with a persistent queue.",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/infra/scheduler.yaml"))
    parser.add_argument("--state-dir", type=Path, help="override config state_dir")
    subparsers = parser.add_subparsers(dest="command_name", required=True)

    submit = subparsers.add_parser("submit", help="enqueue a job")
    submit.add_argument("--name", required=True)
    submit.add_argument("--gpu-count", type=int, default=0)
    submit.add_argument("--gpu-mem-mb", type=int, default=0)
    submit.add_argument("--cpu-threads", type=int, default=1)
    submit.add_argument("--walltime", type=int, required=True, help="seconds")
    submit.add_argument("--priority", type=int, default=0)
    submit.add_argument("--batch", default="default")
    submit.add_argument("--cwd", type=Path)
    submit.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    submit.add_argument("--artifact-dir", type=Path)
    submit.add_argument("--json", action="store_true")
    submit.add_argument("cmd", nargs=argparse.REMAINDER)
    submit.set_defaults(func=cmd_submit)

    status = subparsers.add_parser("status", help="show queue and job state")
    status.add_argument("job_id", nargs="?")
    status.add_argument("--state", action="append")
    status.add_argument("--batch")
    status.add_argument("--limit", type=int, default=50)
    status.add_argument("--json", action="store_true")
    status.set_defaults(func=cmd_status)

    run = subparsers.add_parser("run", help="run the scheduler loop")
    run.add_argument("--drain", action="store_true", help="exit when queue is empty")
    run.set_defaults(func=cmd_run)

    cancel = subparsers.add_parser("cancel", help="cancel a queued or running job")
    cancel.add_argument("job_id")
    cancel.set_defaults(func=cmd_cancel)

    retry = subparsers.add_parser("retry", help="requeue a terminal job")
    retry.add_argument("job_id")
    retry.set_defaults(func=cmd_retry)

    preempt = subparsers.add_parser("preempt", help="raise priority or stop a running job")
    preempt.add_argument("job_id")
    preempt.set_defaults(func=cmd_preempt)

    logs = subparsers.add_parser("logs", help="print latest stdout/stderr")
    logs.add_argument("job_id")
    logs.add_argument("--tail", type=int, default=100)
    logs.set_defaults(func=cmd_logs)

    stats = subparsers.add_parser("stats", help="makespan and JCT statistics")
    stats.add_argument("--batch")
    stats.add_argument("--json", action="store_true")
    stats.set_defaults(func=cmd_stats)

    report = subparsers.add_parser("report", help="workload-characterization metrics")
    report.add_argument("--batch")
    report.add_argument("--json", action="store_true")
    report.set_defaults(func=cmd_report)

    manifest = subparsers.add_parser("manifest", help="print an artifact manifest")
    manifest.add_argument("job_id")
    manifest.add_argument("--output", type=Path)
    manifest.set_defaults(func=cmd_manifest)

    verify = subparsers.add_parser("verify", help="verify a manifest against a directory")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("root", type=Path)
    verify.add_argument("--json", action="store_true")
    verify.set_defaults(func=cmd_verify)

    doctor = subparsers.add_parser("doctor", help="inspect resources and tools")
    doctor.set_defaults(func=cmd_doctor)

    metrics = subparsers.add_parser("metrics", help="print one job's metrics")
    metrics.add_argument("job_id")
    metrics.set_defaults(func=cmd_metrics)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
