#!/usr/bin/env python3
"""Scaffold a Method or Experiment record with the next free ID.

IDs are allocated from existing file names, so a new record cannot reuse an
ID. The templates live in .agents/templates/.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = Path("docs/03_Methods_Experiments")
TEMPLATES = Path(".agents/templates")
TASKS = ("emotion", "seizure", "sleep", "motor_imagery", "clinical_binary")


def next_id(root: Path, prefix: str) -> str:
    numbers = []
    for path in (root / RECORDS).rglob("*.md"):
        match = re.match(rf"{prefix}-(\d{{3}})", path.name)
        if match:
            numbers.append(int(match.group(1)))
    return f"{prefix}-{max(numbers, default=0) + 1:03d}"


def create_method(root: Path, task: str, slug: str, title: str) -> Path:
    if task not in TASKS:
        raise SystemExit(f"unknown task {task!r}; choose from {TASKS}")
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", slug):
        raise SystemExit("method slug must be lower_snake_case")
    record_id = next_id(root, "M")
    target = root / RECORDS / task / f"{record_id}_{slug}"
    if target.exists():
        raise SystemExit(f"refuse to overwrite {target}")
    text = (root / TEMPLATES / "Method.md").read_text(encoding="utf-8")
    text = text.replace("# M-xxx：方法名称", f"# {record_id}：{title}", 1)
    target.mkdir(parents=True)
    (target / "Method.md").write_text(text, encoding="utf-8")
    return target / "Method.md"


def append_experiment_index(index: Path, record_id: str, title: str, filename: str) -> None:
    lines = index.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("## 实验索引")), None)
    if start is None:
        raise SystemExit(f"{index} has no 实验索引 section")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines)
    )
    last_row = max(
        (i for i in range(start, end) if lines[i].startswith("|")), default=start + 1
    )
    lines.insert(last_row + 1, f"| {record_id} | {title} | [{record_id}]({filename}) |")
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")


def create_experiment(root: Path, method: str, slug: str, title: str) -> Path:
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", slug):
        raise SystemExit("experiment slug must be lower_snake_case")
    matches = [
        path.parent
        for path in (root / RECORDS).rglob("Method.md")
        if path.parent.name == method
    ]
    if len(matches) != 1:
        raise SystemExit(f"method record {method!r} matched {len(matches)} directories")
    method_dir = matches[0]
    record_id = next_id(root, "EXP")
    filename = f"{record_id}_{slug}.md"
    target = method_dir / filename
    if target.exists():
        raise SystemExit(f"refuse to overwrite {target}")
    text = (root / TEMPLATES / "Experiment.md").read_text(encoding="utf-8")
    text = text.replace("# EXP-xxx：实验名称", f"# {record_id}：{title}", 1)
    target.write_text(text, encoding="utf-8")
    append_experiment_index(method_dir / "Method.md", record_id, title, filename)
    return target


def create_task_experiment(root: Path, task: str, slug: str, title: str) -> Path:
    """Create an experiment directly under a task directory and update its index."""
    if task not in TASKS:
        raise SystemExit(f"unknown task {task!r}; choose from {TASKS}")
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", slug):
        raise SystemExit("experiment slug must be lower_snake_case")
    record_id = next_id(root, "EXP")
    filename = f"{record_id}_{slug}.md"
    target = root / RECORDS / task / filename
    if target.exists():
        raise SystemExit(f"refuse to overwrite {target}")
    text = (root / TEMPLATES / "Experiment.md").read_text(encoding="utf-8")
    text = text.replace("# EXP-xxx：实验名称", f"# {record_id}：{title}", 1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    append_experiment_index(target.parent / "README.md", record_id, title, filename)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)

    method = commands.add_parser("method")
    method.add_argument("--task", required=True, choices=TASKS)
    method.add_argument("slug")
    method.add_argument("title")

    experiment = commands.add_parser("experiment")
    target = experiment.add_mutually_exclusive_group(required=True)
    target.add_argument("--task", choices=TASKS)
    target.add_argument("--method")
    experiment.add_argument("slug")
    experiment.add_argument("title")

    args = parser.parse_args()
    if args.command == "method":
        path = create_method(args.root, args.task, args.slug, args.title)
    elif args.task:
        path = create_task_experiment(args.root, args.task, args.slug, args.title)
    else:
        path = create_experiment(args.root, args.method, args.slug, args.title)
    print(path.relative_to(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
