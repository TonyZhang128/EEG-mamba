from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch

SOURCE_PATHS = (
    "src",
    "scripts",
    "configs",
    "tools",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
)
SOURCE_STATE = Path(".source-state.json")


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_state() -> dict[str, object]:
    """Read the local commit/dirty record uploaded with a Git-free replica."""
    try:
        return json.loads(SOURCE_STATE.read_text())
    except (OSError, ValueError):
        return {}


def git_state() -> dict[str, object]:
    commit = _git("rev-parse", "HEAD")
    dirty = _git("status", "--porcelain")
    if commit is not None:
        return {"commit": commit, "dirty": None if dirty is None else bool(dirty)}
    state = _source_state()
    result: dict[str, object] = {"commit": state.get("commit"), "dirty": state.get("dirty")}
    if state:
        result["source_state"] = state.get("generated_at")
    return result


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


def _git_files() -> list[str]:
    output = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            *SOURCE_PATHS,
        ],
        stderr=subprocess.DEVNULL,
    )
    return sorted(set(output.decode().split("\0")) - {""})


def _walk_files() -> list[str]:
    """List the same source paths when the server replica has no `.git`."""
    paths = []
    for name in SOURCE_PATHS:
        path = Path(name)
        if path.is_file():
            paths.append(name)
        elif path.is_dir():
            paths.extend(
                str(file)
                for file in path.rglob("*")
                if file.is_file() and "__pycache__" not in file.parts and file.suffix != ".pyc"
            )
    if SOURCE_STATE.is_file():
        paths.append(str(SOURCE_STATE))
    return sorted(set(paths))


def snapshot_source(path: Path) -> None:
    try:
        paths = _git_files()
    except (OSError, subprocess.CalledProcessError):
        paths = _walk_files()
    with tarfile.open(path, "w:gz") as archive:
        for name in paths:
            if Path(name).is_file():
                archive.add(name)
