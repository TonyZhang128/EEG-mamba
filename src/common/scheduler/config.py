"""Scheduler configuration and GPU/CPU resource discovery."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.common.scheduler.models import GpuSpec, MigSpec, Resources

DEFAULT_STATE_DIR = Path(".scheduler")
DEFAULT_POLL_SECONDS = 1.0
DEFAULT_MEMORY_HEADROOM_MB = 1024


@dataclass(frozen=True)
class TelemetryConfig:
    interval_seconds: float = 2.0
    backend: str = "auto"  # auto, nvidia-smi or dcgm


@dataclass(frozen=True)
class MpsConfig:
    enabled: bool = False
    active_thread_percentage: int | None = None
    pipe_directory: str | None = None


@dataclass(frozen=True)
class SchedulerConfig:
    state_dir: Path
    poll_seconds: float
    resources: Resources
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    mps: MpsConfig = field(default_factory=MpsConfig)
    memory_headroom_mb: int = DEFAULT_MEMORY_HEADROOM_MB
    config_path: Path | None = None


def detect_gpus(mps_enabled: bool = False) -> tuple[GpuSpec, ...]:
    """Return locally visible GPUs. Missing nvidia-smi means no GPU."""
    if shutil.which("nvidia-smi") is None:
        return ()
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    gpus: list[GpuSpec] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            gpus.append(
                GpuSpec(
                    id=parts[0],
                    memory_mb=int(float(parts[1])),
                    mps=mps_enabled,
                    max_jobs=2 if mps_enabled else 1,
                )
            )
        except ValueError:
            continue
    return tuple(gpus)


def parse_gpus(items: list[dict], mps_enabled: bool) -> tuple[GpuSpec, ...]:
    """Parse explicit GPU/MIG entries from YAML."""
    gpus: list[GpuSpec] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise TypeError(f"gpus[{index}] must be a mapping")
        mig_items = item.get("mig") or []
        if mig_items:
            for mig_index, mig in enumerate(mig_items):
                if not isinstance(mig, dict) or "id" not in mig or "memory_mb" not in mig:
                    raise ValueError(f"gpus[{index}].mig[{mig_index}] needs id and memory_mb")
                gpus.append(
                    GpuSpec(
                        id=str(mig["id"]),
                        memory_mb=int(mig["memory_mb"]),
                        mps=False,
                        max_jobs=1,
                        mig=(MigSpec(id=str(mig["id"]), memory_mb=int(mig["memory_mb"])),),
                    )
                )
            continue
        if "memory_mb" not in item:
            raise ValueError(f"gpus[{index}] needs memory_mb")
        gpu_mps = bool(item.get("mps", mps_enabled))
        gpus.append(
            GpuSpec(
                id=str(item.get("id", index)),
                memory_mb=int(item["memory_mb"]),
                mps=gpu_mps,
                max_jobs=int(item.get("max_jobs", 2 if gpu_mps else 1)),
            )
        )
    return tuple(gpus)


def load_config(path: Path | None = None) -> SchedulerConfig:
    """Load config from YAML, with safe defaults for local/CPU use."""
    raw: dict = {}
    config_path = Path(path) if path is not None else None
    if config_path is not None and config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError("scheduler config must be a mapping")

    mps_raw = raw.get("mps") or {}
    if not isinstance(mps_raw, dict):
        raise TypeError("mps must be a mapping")
    mps = MpsConfig(
        enabled=bool(mps_raw.get("enabled", False)),
        active_thread_percentage=(
            None
            if mps_raw.get("active_thread_percentage") is None
            else int(mps_raw["active_thread_percentage"])
        ),
        pipe_directory=(
            None if mps_raw.get("pipe_directory") is None else str(mps_raw["pipe_directory"])
        ),
    )

    telemetry_raw = raw.get("telemetry") or {}
    if not isinstance(telemetry_raw, dict):
        raise TypeError("telemetry must be a mapping")
    telemetry = TelemetryConfig(
        interval_seconds=float(telemetry_raw.get("interval_seconds", 2.0)),
        backend=str(telemetry_raw.get("backend", "auto")),
    )

    resources_raw = raw.get("resources") or {}
    if not isinstance(resources_raw, dict):
        raise TypeError("resources must be a mapping")
    cpu_cores_raw = resources_raw.get("cpu_cores")
    cpu_cores = int(cpu_cores_raw) if cpu_cores_raw is not None else (os.cpu_count() or 1)
    gpus_raw = resources_raw.get("gpus", "auto")
    if gpus_raw in (None, "auto"):
        gpus = detect_gpus(mps.enabled)
    elif isinstance(gpus_raw, list):
        gpus = parse_gpus(gpus_raw, mps.enabled)
    else:
        raise ValueError("resources.gpus must be a list or 'auto'")

    config = SchedulerConfig(
        state_dir=Path(raw.get("state_dir", DEFAULT_STATE_DIR)).expanduser(),
        poll_seconds=float(raw.get("poll_seconds", DEFAULT_POLL_SECONDS)),
        resources=Resources(cpu_cores=cpu_cores, gpus=gpus),
        telemetry=telemetry,
        mps=mps,
        memory_headroom_mb=int(
            resources_raw.get("memory_headroom_mb", DEFAULT_MEMORY_HEADROOM_MB)
        ),
        config_path=config_path,
    )
    validate_config(config)
    return config


def validate_config(config: SchedulerConfig) -> None:
    if config.resources.cpu_cores < 1:
        raise ValueError("resources.cpu_cores must be at least 1")
    if config.poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    if config.telemetry.interval_seconds <= 0:
        raise ValueError("telemetry.interval_seconds must be positive")
    if config.telemetry.backend not in {"auto", "nvidia-smi", "dcgm"}:
        raise ValueError("telemetry.backend must be auto, nvidia-smi or dcgm")
    if config.memory_headroom_mb < 0:
        raise ValueError("resources.memory_headroom_mb cannot be negative")
    if (
        config.mps.active_thread_percentage is not None
        and not 1 <= config.mps.active_thread_percentage <= 100
    ):
        raise ValueError("mps.active_thread_percentage must be in [1, 100]")
    seen: set[str] = set()
    for gpu in config.resources.gpus:
        if not gpu.id:
            raise ValueError("GPU id cannot be empty")
        if gpu.id in seen:
            raise ValueError(f"duplicate GPU id: {gpu.id}")
        seen.add(gpu.id)
        if gpu.memory_mb <= 0:
            raise ValueError(f"GPU {gpu.id} memory_mb must be positive")
        if gpu.max_jobs < 1:
            raise ValueError(f"GPU {gpu.id} max_jobs must be at least 1")
        if gpu.max_jobs > 1 and not gpu.mps:
            raise ValueError(f"GPU {gpu.id} has max_jobs > 1 but mps is disabled")
