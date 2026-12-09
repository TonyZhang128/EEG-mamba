"""PreToolUse guard: refuse to overwrite or delete existing run artifacts.

Historical runs are immutable (AGENTS.md §3). Covers Write/Edit/NotebookEdit
and direct `rm`/`mv`/`truncate`/`shred`/`unlink` targets under runs/. Arbitrary
code that deletes files (e.g. `python -c "shutil.rmtree(...)"`) is outside the
hook's scope.
"""

from __future__ import annotations

import glob
import json
import os
import shlex
import sys
from pathlib import Path

FILE_TOOLS = {"Write", "Edit", "NotebookEdit"}
DESTRUCTIVE = {"rm", "mv", "truncate", "shred", "unlink"}
PREFIXES = {"sudo", "env", "command", "time", "nohup"}


def _segments(command: str) -> list[list[str]]:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return []
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in {";", "&&", "||", "|", "&"}:
            if current:
                segments.append(current)
            current = []
        else:
            current.append(token)
    if current:
        segments.append(current)
    return segments


def _destructive_targets(command: str) -> list[str]:
    targets: list[str] = []
    for segment in _segments(command):
        index = 0
        while index < len(segment) and segment[index] in PREFIXES:
            index += 1
        if index >= len(segment) or Path(segment[index]).name not in DESTRUCTIVE:
            continue
        targets.extend(arg for arg in segment[index + 1 :] if not arg.startswith("-"))
    return targets


def _runs_path(base: Path, raw: str) -> Path | None:
    path = Path(raw)
    if not path.is_absolute():
        path = base / path
    try:
        return path.resolve().relative_to((base / "runs").resolve())
    except ValueError:
        return None


def check(payload: dict, root: Path | None = None) -> tuple[int, str]:
    tool_input = payload.get("tool_input") or {}
    tool_name = payload.get("tool_name")

    if tool_name == "Bash":
        command = tool_input.get("command") or ""
        base = Path(
            root
            or os.environ.get("CLAUDE_PROJECT_DIR")
            or payload.get("cwd")
            or "."
        ).resolve()
        for raw in _destructive_targets(command):
            if raw in {"runs", "runs/*", "runs/."}:
                relative = Path(raw)
                return 2, (
                    f"refuse to delete run artifacts: {relative}; "
                    "historical runs are immutable (AGENTS.md §3)"
                )
            relative = _runs_path(base, raw)
            if relative is None:
                continue
            literal = base / "runs" / relative
            if literal.exists() or glob.glob(str(base / raw)):
                return 2, (
                    f"refuse to delete or move existing run artifact: {relative}; "
                    "historical runs are immutable (AGENTS.md §3)"
                )
        return 0, ""

    if tool_name not in FILE_TOOLS:
        return 0, ""
    raw = tool_input.get("file_path")
    if not raw:
        return 0, ""

    base = Path(
        root
        or os.environ.get("CLAUDE_PROJECT_DIR")
        or payload.get("cwd")
        or "."
    ).resolve()
    path = Path(raw)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()

    try:
        relative = path.relative_to((base / "runs").resolve())
    except ValueError:
        return 0, ""
    if path.exists():
        return 2, (
            f"refuse to overwrite existing run artifact: {relative}; "
            "historical runs are immutable (AGENTS.md §3)"
        )
    return 0, ""


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    code, message = check(payload)
    if message:
        print(message, file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
