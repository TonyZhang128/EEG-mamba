from __future__ import annotations

from pathlib import Path

import pytest

from src.common.scheduler.config import load_config


def write_config(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "scheduler.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_cpu_only_config(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
resources:
  cpu_cores: 3
  gpus: []
""",
    )
    config = load_config(path)

    assert config.resources.cpu_cores == 3
    assert config.resources.gpus == ()


def test_mps_gpu_allows_multiple_jobs(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
mps:
  enabled: true
resources:
  cpu_cores: 4
  gpus:
    - id: "0"
      memory_mb: 24000
""",
    )
    config = load_config(path)

    gpu = config.resources.gpus[0]
    assert gpu.mps
    assert gpu.max_jobs == 2


def test_mig_entries_expand_to_devices(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
resources:
  cpu_cores: 4
  gpus:
    - id: "0"
      memory_mb: 80000
      mig:
        - id: "MIG-A"
          memory_mb: 20000
        - id: "MIG-B"
          memory_mb: 20000
""",
    )
    config = load_config(path)

    assert [gpu.id for gpu in config.resources.gpus] == ["MIG-A", "MIG-B"]
    assert all(gpu.max_jobs == 1 for gpu in config.resources.gpus)


def test_max_jobs_without_mps_is_rejected(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        """
resources:
  cpu_cores: 4
  gpus:
    - id: "0"
      memory_mb: 24000
      max_jobs: 2
""",
    )
    with pytest.raises(ValueError, match="mps is disabled"):
        load_config(path)
