"""Core data models shared by the scheduler, store and executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TERMINAL_STATES = frozenset(
    {"completed", "failed", "timeout", "canceled", "preempted", "orphaned"}
)
ACTIVE_STATES = frozenset({"running", "canceling", "preempting"})


@dataclass(frozen=True)
class MigSpec:
    """One MIG instance exposed as an independent schedulable device."""

    id: str
    memory_mb: int


@dataclass(frozen=True)
class GpuSpec:
    """One physical GPU or one MIG instance."""

    id: str
    memory_mb: int
    mps: bool = False
    max_jobs: int = 1
    mig: tuple[MigSpec, ...] = ()


@dataclass(frozen=True)
class Resources:
    cpu_cores: int
    gpus: tuple[GpuSpec, ...] = ()


@dataclass(frozen=True)
class JobSpec:
    """Declared resource request and command for one run."""

    name: str
    command: tuple[str, ...]
    cpu_threads: int
    walltime_sec: int
    gpu_count: int = 0
    gpu_mem_mb: int = 0
    priority: int = 0
    batch: str = "default"
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    artifact_dir: str | None = None


@dataclass
class Job:
    """Persisted job state."""

    id: str
    spec: JobSpec
    state: str
    attempts: int
    created_at: float
    queued_at: float
    job_dir: str
    reason: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    pid: int | None = None
    gpu_ids: tuple[str, ...] = ()
    cpu_cores: tuple[int, ...] = ()
    exit_code: int | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def attempt_dir(self) -> Path:
        """Directory of the latest (or upcoming) attempt."""
        return Path(self.job_dir) / f"attempt-{max(self.attempts, 1)}"
