from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state() -> dict[str, object]:
    commit = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    return {"commit": commit, "dirty": None if dirty is None else bool(dirty)}


def collect_env() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        **git_state(),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_source(path: Path) -> None:
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
                "--",
                "src",
                "scripts",
                "configs",
                "tools",
                "pyproject.toml",
                "uv.lock",
                ".python-version",
            ]
        )
        .decode()
        .split("\0")
    )
    with tarfile.open(path, "w:gz") as archive:
        for name in sorted(set(paths) - {""}):
            if Path(name).is_file():
                archive.add(name)
