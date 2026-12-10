"""Artifact manifests and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(root: Path, exclude: Iterable[Path] = ()) -> dict[str, str]:
    """Hash every regular file under root, keyed by POSIX relative path."""
    root = Path(root).resolve()
    excluded = {Path(path).resolve() for path in exclude}
    if not root.exists():
        return {}
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        resolved = path.resolve()
        if not path.is_file() or path.is_symlink() or resolved in excluded:
            continue
        files[path.relative_to(root).as_posix()] = sha256_file(path)
    return files


def write_manifest(path: Path, root: Path, files: dict[str, str]) -> dict:
    payload = {
        "root": str(Path(root).resolve()),
        "created_at": time.time(),
        "files": files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return payload


def load_manifest(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_manifest(manifest_path: Path, root: Path) -> dict:
    manifest = load_manifest(manifest_path)
    root = Path(root)
    missing: list[str] = []
    mismatched: list[dict] = []
    checked = 0
    for relative, expected in manifest.get("files", {}).items():
        target = root / relative
        if not target.is_file():
            missing.append(relative)
            continue
        checked += 1
        actual = sha256_file(target)
        if actual != expected:
            mismatched.append({"path": relative, "expected": expected, "actual": actual})
    return {
        "ok": not missing and not mismatched,
        "checked": checked,
        "missing": missing,
        "mismatched": mismatched,
    }
