#!/usr/bin/env python3
"""Mechanical checks for agent-facing docs, records and harness settings.

Every rule that can be checked by a machine lives here instead of in prose.
Run via `scripts/check.sh`; failures print one line each and exit 1.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Generated or local-only trees are not expected in a clean clone.
SKIP_PREFIXES = (
    ".agents/skills/autodl-autogpu/",
    ".agents/skills/claude-eeg/references/",
    ".agents/templates/",
    "runs/",
    "data/",
    ".venv/",
    ".git/",
)

REQUIRED_ASKS = (
    "Bash(git commit *)",
    "Bash(git push *)",
    "Bash(gh repo create *)",
    "Bash(git remote add *)",
    "Edit(./AGENTS.md)",
    "Edit(./docs/01_benchmark/**)",
    "Edit(./.claude/settings.json)",
)

REQUIRED_SKILLS = ("autodl-autogpu", "claude-eeg", "eeg-claude-worker")

TEMPLATE_SECTIONS = {
    ".agents/templates/Method.md": (
        "算法动机",
        "数学原理",
        "模型架构",
        "实现细节",
        "创新点与局限",
        "实验索引",
    ),
    ".agents/templates/Experiment.md": (
        "目的与判定标准",
        "协议与配置",
        "可追溯信息",
        "结果",
        "分析",
        "结论与后续行动",
    ),
}

DATE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
LINK = re.compile(r"\]\(([^)]+)\)")
FENCE = re.compile(r"```.*?```", re.S)
INLINE = re.compile(r"`[^`\n]*`")


def tracked_markdown(root: Path) -> list[Path]:
    try:
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if Path(top).resolve() != root.resolve():
            raise subprocess.CalledProcessError(1, "git")
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        files = [root / line for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        files = list(root.rglob("*.md"))
    return sorted(f for f in files if f.is_file())


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _skipped(path: str) -> bool:
    return path.startswith(SKIP_PREFIXES)


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _heading_anchors(path: Path) -> set[str]:
    anchors = set()
    source = FENCE.sub("", path.read_text(encoding="utf-8", errors="replace"))
    for heading in re.findall(r"^#{1,6}[ \t]+(.+)", source, re.M):
        slug = re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-")
        anchor = slug
        suffix = 1
        while anchor in anchors:
            anchor = f"{slug}-{suffix}"
            suffix += 1
        anchors.add(anchor)
    return anchors


def check_links(root: Path) -> list[str]:
    errors = []
    benchmark = root / "docs" / "01_benchmark"
    for path in tracked_markdown(root):
        rel = _relative(root, path)
        if _skipped(rel):
            continue
        text = FENCE.sub("", path.read_text(encoding="utf-8", errors="replace"))
        for target in LINK.findall(text):
            target = target.strip().split(' "')[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            if any(ch in target for ch in "<>{}$"):
                continue
            name, _, anchor = target.partition("#")
            name = name.split("?", 1)[0]
            if name.startswith("/"):
                continue
            resolved = (path.parent / name).resolve() if name else path.resolve()
            if any(_is_under(resolved, root / local) for local in ("runs", "data", "paper")):
                continue
            if not resolved.exists():
                errors.append(f"{rel}: broken link -> {target}")
            elif anchor and resolved.suffix == ".md" and _is_under(resolved, benchmark):
                if unquote(anchor) not in _heading_anchors(resolved):
                    errors.append(f"{rel}: broken anchor -> {target}")
    return errors


def id_definitions(root: Path) -> dict[str, set[str]]:
    definitions: dict[str, set[str]] = {"EXP": set(), "M": set(), "RQ": set(), "BP": set()}

    for path in tracked_markdown(root):
        rel = _relative(root, path)
        if _skipped(rel):
            continue
        match = re.search(r"\bEXP-(\d{3})", path.name)
        if match:
            definitions["EXP"].add(match.group(1))
        if path.name == "Method.md" and re.fullmatch(r"M-\d{3}_.+", path.parent.name):
            definitions["M"].add(re.search(r"\d{3}", path.parent.name).group(0))

    for rel, namespace in (
        ("docs/00_Research_Overview.md", "RQ"),
        ("docs/01_benchmark/README.md", "BP"),
        ("docs/archive/Protocol_History.md", "BP"),
    ):
        path = root / rel
        if path.is_file():
            definitions[namespace].update(
                re.findall(rf"\b{namespace}-(\d{{3}})", path.read_text(encoding="utf-8"))
            )
    return definitions


def check_ids(root: Path) -> list[str]:
    errors = []
    definitions = id_definitions(root)

    seen: dict[str, str] = {}
    for path in tracked_markdown(root):
        rel = _relative(root, path)
        if _skipped(rel) or not rel.startswith("docs/03_Methods_Experiments/"):
            continue
        match = re.match(r"EXP-(\d{3})", path.name)
        if not match:
            continue
        key = match.group(1)
        if key in seen:
            errors.append(f"duplicate EXP-{key}: {seen[key]} and {rel}")
        seen[key] = rel

    references = {
        "EXP": set(),
        "M": set(),
        "RQ": set(),
        "BP": set(),
    }
    for path in tracked_markdown(root):
        rel = _relative(root, path)
        if _skipped(rel):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for namespace in references:
            references[namespace].update(re.findall(rf"\b{namespace}-(\d{{3}})\b", text))
    for namespace, numbers in references.items():
        for number in sorted(numbers - definitions[namespace]):
            errors.append(f"undefined {namespace}-{number} (referenced but no definition)")
    return errors


def check_agent_contract(root: Path) -> list[str]:
    errors = []
    agents = root / "AGENTS.md"
    if agents.is_file():
        text = agents.read_text(encoding="utf-8")
        if DATE.search(text):
            errors.append("AGENTS.md: dated state found; move it to .autodl/ or docs/05")
        for key in ("instance_id", "ssh_alias", "data_dir", "env_setup"):
            if f"- {key}:" in text:
                errors.append(f"AGENTS.md: server parameter {key!r} must live in .autodl/")
    else:
        errors.append("AGENTS.md missing")

    claude = (root / "CLAUDE.md").read_text(encoding="utf-8") if (root / "CLAUDE.md").is_file() else ""
    for token in ("@AGENTS.md", "@.autodl/autodl.local.md"):
        if token not in claude:
            errors.append(f"CLAUDE.md: missing import {token}")

    settings_path = root / ".claude/settings.json"
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return errors + [f".claude/settings.json: {exc}"]

    asks = set(settings.get("permissions", {}).get("ask", []))
    for required in REQUIRED_ASKS:
        if required not in asks:
            errors.append(f".claude/settings.json: ask rule missing -> {required}")
    for rule in sorted(asks):
        if rule.startswith("Write("):
            errors.append(
                f".claude/settings.json: {rule} never matches; "
                "Edit(path) rules cover all file-editing tools"
            )
    hooks = settings.get("hooks", {}).get("PreToolUse", [])
    guard = [
        hook
        for group in hooks
        for hook in group.get("hooks", [])
        if "guard_runs.py" in hook.get("command", "")
        or "tools.guard_runs" in hook.get("command", "")
    ]
    if not guard:
        errors.append(".claude/settings.json: guard_runs.py PreToolUse hook missing")

    skills = root / ".claude/skills"
    if not skills.is_dir():
        errors.append(".claude/skills missing; project skills are not registered")
    else:
        for name in REQUIRED_SKILLS:
            if not (skills / name / "SKILL.md").is_file():
                errors.append(f".claude/skills/{name}: required project skill missing")
        for entry in sorted(skills.iterdir()):
            skill_md = entry / "SKILL.md"
            if not skill_md.is_file():
                errors.append(f".claude/skills/{entry.name}: SKILL.md not found")
                continue
            head = skill_md.read_text(encoding="utf-8").split("---", 2)
            if len(head) < 3:
                errors.append(f".claude/skills/{entry.name}: missing frontmatter")
                continue
            front = head[1]
            name = re.search(r"^name:\s*(\S+)", front, re.M)
            desc = re.search(r"^description:\s*(.+)", front, re.M)
            if not name or name.group(1) != entry.name:
                errors.append(f".claude/skills/{entry.name}: frontmatter name mismatch")
            if not desc or not desc.group(1).strip():
                errors.append(f".claude/skills/{entry.name}: empty description")
    return errors


def check_templates(root: Path) -> list[str]:
    errors = []
    for rel, sections in TEMPLATE_SECTIONS.items():
        path = root / rel
        if not path.is_file():
            errors.append(f"{rel}: template missing")
            continue
        text = path.read_text(encoding="utf-8")
        for section in sections:
            if not re.search(rf"^#+\s*{re.escape(section)}", text, re.M):
                errors.append(f"{rel}: missing section {section!r}")
    return errors


def check_records(root: Path) -> list[str]:
    """A record marked complete must not still contain template placeholders."""
    errors = []
    records = root / "docs/03_Methods_Experiments"
    if not records.is_dir():
        return errors
    for path in sorted(records.rglob("*.md")):
        if _skipped(_relative(root, path)):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        status = re.search(r"状态[:：]\s*(\S+)", text)
        if status and status.group(1).startswith("完成") and "待填写" in text:
            errors.append(f"{_relative(root, path)}: completed record still has 待填写")
    return errors


def check_record_names(root: Path) -> list[str]:
    """Record files and directories must pair the ID with a short name."""
    errors = []
    records = root / "docs/03_Methods_Experiments"
    if not records.is_dir():
        return errors
    exp_name = re.compile(r"EXP-\d{3}_[a-z0-9]+(?:_[a-z0-9]+)*\.md")
    method_name = re.compile(r"M-\d{3}_[a-z0-9]+(?:_[a-z0-9]+)*")
    for path in sorted(records.rglob("EXP-*.md")):
        if not exp_name.fullmatch(path.name):
            errors.append(f"{_relative(root, path)}: name must be EXP-xxx_<slug>.md")
    for path in sorted(records.rglob("Method.md")):
        if not method_name.fullmatch(path.parent.name):
            errors.append(
                f"{_relative(root, path.parent)}: name must be M-xxx_<slug>"
            )
    return errors


def check_results_matrix(root: Path) -> list[str]:
    from tools.build_results_matrix import FIELDS

    path = root / "docs/06_Results_Matrix.csv"
    if not path.is_file():
        return ["docs/06_Results_Matrix.csv: missing"]
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    if header != FIELDS:
        return [f"docs/06_Results_Matrix.csv: header drift {header} != {FIELDS}"]
    return []


def run_all(root: Path = ROOT) -> list[str]:
    return (
        check_links(root)
        + check_ids(root)
        + check_agent_contract(root)
        + check_templates(root)
        + check_records(root)
        + check_record_names(root)
        + check_results_matrix(root)
    )


def main() -> int:
    errors = run_all()
    for error in errors:
        print(error)
    if errors:
        print(f"\n{len(errors)} doc check failure(s)")
        return 1
    print("doc checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
