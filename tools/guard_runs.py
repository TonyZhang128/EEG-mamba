"""PreToolUse guard: refuse to overwrite an existing file under runs/.

Historical runs are immutable (AGENTS.md §3). The hook only covers edits made
through Claude Code's Write/Edit/NotebookEdit tools; scripts invoked with Bash
are outside its scope.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FILE_TOOLS = {"Write", "Edit", "NotebookEdit"}


def check(payload: dict, root: Path | None = None) -> tuple[int, str]:
    if payload.get("tool_name") not in FILE_TOOLS:
        return 0, ""
    tool_input = payload.get("tool_input") or {}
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
