"""Subprocess execution with GPU assignment, CPU affinity, timeout and telemetry."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.common.scheduler import artifacts, telemetry
from src.common.scheduler.config import SchedulerConfig
from src.common.scheduler.models import Job
from src.common.scheduler.policy import Placement
from src.common.scheduler.store import Store

logger = logging.getLogger(__name__)
KILL_GRACE_SECONDS = 5.0


@dataclass
class _Running:
    job: Job
    process: subprocess.Popen
    attempt_dir: Path
    start_monotonic: float
    samples: list[telemetry.GpuSample] = field(default_factory=list)
    kill_deadline: float | None = None
    timed_out: bool = False


def _bind_cpu(cores: tuple[int, ...]):
    def bind() -> None:
        if cores and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(cores))
            except OSError:
                pass

    return bind


def _kill_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    try:
        os.killpg(os.getpgid(process.pid), sig)
    except (ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except (ProcessLookupError, PermissionError):
            pass


def _expand_scheduler_vars(value: str, job_id: str, job_dir: Path, output_dir: Path) -> str:
    """Expand only scheduler-provided placeholders, not arbitrary shell variables."""
    replacements = {
        "SCHEDULER_JOB_ID": job_id,
        "SCHEDULER_JOB_DIR": str(job_dir),
        "SCHEDULER_OUTPUT_DIR": str(output_dir),
    }
    for name, replacement in replacements.items():
        value = value.replace(f"${{{name}}}", replacement).replace(f"${name}", replacement)
    return value


class Executor:
    """Owns running child processes for one scheduler daemon."""

    def __init__(self, store: Store, config: SchedulerConfig):
        self.store = store
        self.config = config
        self.running: dict[str, _Running] = {}
        self._last_sample = 0.0

    def start(self, job: Job, placement: Placement) -> None:
        attempt = job.attempts + 1
        attempt_dir = Path(job.job_dir) / f"attempt-{attempt}"
        output_dir = attempt_dir / "output"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = attempt_dir / "stdout.log"
        stderr_path = attempt_dir / "stderr.log"

        env = os.environ.copy()
        env.update(job.spec.env)
        for name in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        ):
            env.setdefault(name, str(job.spec.cpu_threads))
        env["SCHEDULER_JOB_ID"] = job.id
        env["SCHEDULER_JOB_DIR"] = str(attempt_dir)
        env["SCHEDULER_OUTPUT_DIR"] = str(output_dir)
        env["PYTHONUNBUFFERED"] = "1"
        if placement.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(placement.gpu_ids)
        else:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        assigned_mps = any(
            gpu.id in placement.gpu_ids and gpu.mps for gpu in self.config.resources.gpus
        )
        if self.config.mps.enabled or assigned_mps:
            if self.config.mps.pipe_directory:
                env["CUDA_MPS_PIPE_DIRECTORY"] = self.config.mps.pipe_directory
            if self.config.mps.active_thread_percentage is not None:
                env.setdefault(
                    "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
                    str(self.config.mps.active_thread_percentage),
                )

        cwd = Path(job.spec.cwd) if job.spec.cwd else None
        logger.info(
            "launch %s %s gpu=%s cpu=%s",
            job.id,
            job.spec.name,
            ",".join(placement.gpu_ids) or "-",
            ",".join(str(core) for core in placement.cpu_cores) or "-",
        )
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            process = subprocess.Popen(
                [
                    _expand_scheduler_vars(arg, job.id, attempt_dir, output_dir)
                    for arg in job.spec.command
                ],
                cwd=cwd,
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                preexec_fn=_bind_cpu(placement.cpu_cores),  # noqa: PLW1509
            )

        started = self.store.start_job(job.id, process.pid, placement.gpu_ids, placement.cpu_cores)
        self.running[job.id] = _Running(
            job=started,
            process=process,
            attempt_dir=attempt_dir,
            start_monotonic=time.monotonic(),
        )
        self._last_sample = 0.0

    def tick(self) -> None:
        self._sample()
        now = time.monotonic()
        for job_id, running in list(self.running.items()):
            current = self.store.get(job_id)
            if current is None:
                _kill_group(running.process, signal.SIGKILL)
                self.running.pop(job_id, None)
                continue

            if (
                current.state in {"canceling", "preempting"}
                and running.kill_deadline is None
            ):
                logger.info("%s %s", job_id, current.state)
                _kill_group(running.process, signal.SIGTERM)
                running.kill_deadline = now + KILL_GRACE_SECONDS

            elapsed = now - running.start_monotonic
            if elapsed > running.job.spec.walltime_sec and running.kill_deadline is None:
                logger.warning("%s exceeded walltime %.0fs", job_id, running.job.spec.walltime_sec)
                running.timed_out = True
                _kill_group(running.process, signal.SIGTERM)
                running.kill_deadline = now + KILL_GRACE_SECONDS

            if running.kill_deadline is not None and now > running.kill_deadline:
                _kill_group(running.process, signal.SIGKILL)
                running.kill_deadline = now + KILL_GRACE_SECONDS

            exit_code = running.process.poll()
            if exit_code is not None:
                self._finalize(running, current, exit_code)

    def _sample(self) -> None:
        now = time.monotonic()
        if now - self._last_sample < self.config.telemetry.interval_seconds:
            return
        gpu_ids = sorted({gpu for running in self.running.values() for gpu in running.job.gpu_ids})
        self._last_sample = now
        if not gpu_ids:
            return
        try:
            latest = telemetry.snapshot(
                gpu_ids,
                backend=self.config.telemetry.backend,
                timeout=max(1.0, self.config.telemetry.interval_seconds),
            )
        except Exception:  # telemetry must never break scheduling
            logger.exception("GPU telemetry failed")
            return
        for running in self.running.values():
            for gpu_id in running.job.gpu_ids:
                values = latest.get(gpu_id)
                if values:
                    running.samples.append(
                        telemetry.GpuSample(at=time.time(), gpu_id=gpu_id, **values)
                    )

    def _finalize(self, running: _Running, current: Job, exit_code: int) -> None:
        elapsed = time.monotonic() - running.start_monotonic
        current = self.store.get(current.id) or current
        if current.state == "preempting":
            state = "preempted"
            reason = "preempted"
        elif current.state == "canceling":
            state = "canceled"
            reason = "canceled"
        elif running.timed_out:
            state = "timeout"
            reason = f"walltime {running.job.spec.walltime_sec}s exceeded"
        elif exit_code == 0:
            state = "completed"
            reason = None
        else:
            state = "failed"
            reason = f"exit code {exit_code}"

        metrics = {
            "actual_sec": elapsed,
            "exit_code": exit_code,
            "gpu_ids": list(running.job.gpu_ids),
            "cpu_cores": list(running.job.cpu_cores),
            **telemetry.summarize(running.samples),
        }
        telemetry.write_csv(running.attempt_dir / "gpu_samples.csv", running.samples)
        (running.attempt_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        artifact_root = self._artifact_root(running, current)
        snapshot = {
            "id": current.id,
            "name": current.spec.name,
            "batch": current.spec.batch,
            "command": list(current.spec.command),
            "cwd": current.spec.cwd,
            "state": state,
            "reason": reason,
            "attempt": current.attempts,
            "started_at": current.started_at,
            "finished_at": time.time(),
            "walltime_sec": current.spec.walltime_sec,
            "gpu_count": current.spec.gpu_count,
            "gpu_mem_mb": current.spec.gpu_mem_mb,
            "gpu_ids": list(current.gpu_ids),
            "cpu_threads": current.spec.cpu_threads,
            "cpu_cores": list(current.cpu_cores),
            "metrics": metrics,
            "artifact_root": str(artifact_root),
        }
        (running.attempt_dir / "job.json").write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        manifest_path = running.attempt_dir / "manifest.json"
        files = artifacts.build_manifest(artifact_root, exclude=(manifest_path,))
        artifacts.write_manifest(manifest_path, artifact_root, files)
        metrics["artifact_files"] = len(files)
        metrics["manifest"] = str(manifest_path)

        logger.info(
            "finish %s %s state=%s exit=%s elapsed=%.1fs",
            current.id,
            current.spec.name,
            state,
            exit_code,
            elapsed,
        )
        self.store.finish_job(
            current.id, state, exit_code=exit_code, metrics=metrics, reason=reason
        )
        if state == "preempted":
            self.store.requeue(current.id, priority=max(current.spec.priority, 100))
        self.running.pop(current.id, None)

    @staticmethod
    def _artifact_root(running: _Running, job: Job) -> Path:
        if job.spec.artifact_dir:
            expanded = _expand_scheduler_vars(
                job.spec.artifact_dir,
                job.id,
                running.attempt_dir,
                running.attempt_dir / "output",
            )
            path = Path(expanded).expanduser()
            if not path.is_absolute():
                base = Path(job.spec.cwd) if job.spec.cwd else Path.cwd()
                path = base / path
            return path.resolve()
        return running.attempt_dir / "output"
