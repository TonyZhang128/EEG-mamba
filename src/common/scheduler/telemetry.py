"""GPU telemetry: nvidia-smi snapshots plus optional DCGM SM/DRAM activity."""

from __future__ import annotations

import csv
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class GpuSample:
    at: float
    gpu_id: str
    memory_used_mb: float | None = None
    gpu_util_pct: float | None = None
    memory_util_pct: float | None = None
    sm_active_ratio: float | None = None
    memory_bw_ratio: float | None = None


def _run(command: list[str], timeout: float) -> str:
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.DEVNULL, timeout=timeout
        )
    except (OSError, subprocess.SubprocessError):
        return ""


def _float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def parse_nvidia_smi(text: str) -> dict[str, dict]:
    """Parse ``index, memory.used, utilization.gpu, utilization.memory`` rows."""
    parsed: dict[str, dict] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        gpu_id = parts[0]
        parsed[gpu_id] = {
            "memory_used_mb": _float(parts[1]),
            "gpu_util_pct": _float(parts[2]),
            "memory_util_pct": _float(parts[3]),
        }
    return parsed


def parse_dcgm(text: str) -> dict[str, dict]:
    """Parse ``dcgmi dmon -e 1002,1005`` output.

    Rows look like ``GPU 0 0.552 0.123`` or ``0 0.552 0.123``. The last two
    numeric columns are SM active ratio and DRAM/memory-bandwidth activity.
    """
    parsed: dict[str, dict] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if parts and parts[0].upper() == "GPU":
            parts = parts[1:]
        if len(parts) < 3:
            continue
        gpu_id = parts[0]
        sm_active = _float(parts[-2])
        memory_bw = _float(parts[-1])
        if sm_active is None or memory_bw is None:
            continue
        parsed[gpu_id] = {
            "sm_active_ratio": sm_active,
            "memory_bw_ratio": memory_bw,
        }
    return parsed


def _nvidia_smi_snapshot(gpu_ids: set[str], timeout: float) -> dict[str, dict]:
    if shutil.which("nvidia-smi") is None:
        return {}
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,utilization.gpu,utilization.memory",
        "--format=csv,noheader,nounits",
    ]
    if gpu_ids and all(gpu_id.isdigit() for gpu_id in gpu_ids):
        command.extend(["-i", ",".join(sorted(gpu_ids, key=int))])
    parsed = parse_nvidia_smi(_run(command, timeout))
    return {gpu_id: fields for gpu_id, fields in parsed.items() if gpu_id in gpu_ids}


def _dcgm_snapshot(gpu_ids: set[str], timeout: float) -> dict[str, dict]:
    if shutil.which("dcgmi") is None:
        return {}
    text = _run(
        ["dcgmi", "dmon", "-e", "1002,1005", "-d", "1000", "-c", "1"],
        timeout=timeout + 2,
    )
    parsed = parse_dcgm(text)
    return {gpu_id: fields for gpu_id, fields in parsed.items() if gpu_id in gpu_ids}


def snapshot(
    gpu_ids: Sequence[str], backend: str = "auto", timeout: float = 5.0
) -> dict[str, dict]:
    """Return the latest telemetry keyed by configured GPU id."""
    wanted = {str(gpu_id) for gpu_id in gpu_ids if str(gpu_id)}
    if not wanted:
        return {}
    merged: dict[str, dict] = {}
    if backend in {"auto", "nvidia-smi"}:
        merged.update(_nvidia_smi_snapshot(wanted, timeout))
    if backend in {"auto", "dcgm"}:
        for gpu_id, values in _dcgm_snapshot(wanted, timeout).items():
            merged.setdefault(gpu_id, {}).update(values)
    return merged


def summarize(samples: Sequence[GpuSample]) -> dict:
    def values(name: str) -> list[float]:
        return [
            value
            for sample in samples
            for value in [getattr(sample, name)]
            if value is not None
        ]

    def avg(name: str) -> float | None:
        items = values(name)
        return sum(items) / len(items) if items else None

    def peak(name: str) -> float | None:
        items = values(name)
        return max(items) if items else None

    return {
        "samples": len(samples),
        "peak_memory_mb": peak("memory_used_mb"),
        "avg_gpu_util_pct": avg("gpu_util_pct"),
        "max_gpu_util_pct": peak("gpu_util_pct"),
        "avg_memory_util_pct": avg("memory_util_pct"),
        "max_memory_util_pct": peak("memory_util_pct"),
        "avg_sm_active_ratio": avg("sm_active_ratio"),
        "max_sm_active_ratio": peak("sm_active_ratio"),
        "avg_memory_bw_ratio": avg("memory_bw_ratio"),
        "max_memory_bw_ratio": peak("memory_bw_ratio"),
    }


def write_csv(path: Path, samples: Sequence[GpuSample]) -> None:
    names = [field.name for field in fields(GpuSample)]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for sample in samples:
            writer.writerow({name: getattr(sample, name) for name in names})


def sample_now(gpu_id: str) -> GpuSample | None:
    """Convenience for ad-hoc profiling."""
    data = snapshot([gpu_id]).get(str(gpu_id))
    if not data:
        return None
    return GpuSample(at=time.time(), gpu_id=str(gpu_id), **data)
