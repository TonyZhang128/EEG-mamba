"""Selective sync between the local workspace and the AutoDL replica.

Local Git is the source of truth. The server receives only what a run needs:
source code, the lockfile, the processed DEAP cache and the EEGMamba checkpoint.
Run records come back; weights and tensorboards stay on the server.

The server replica has no `.git`. `up` writes `.source-state.json` with the local
commit/dirty state, and `src/common/utils/env.py` reads it when Git is unavailable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_PATHS = (
    "src",
    "scripts",
    "configs",
    "tools",
    "tests",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
)
DATA_PATHS = ("data/processed/deap", "data/pretrained/eegmamba")
DATA_FILES = (
    "data/processed/deap/X_eeg.npy",
    "data/processed/deap/y.npy",
    "data/processed/deap/meta.json",
    "data/processed/deap/source_sha256.json",
    "data/pretrained/eegmamba/pretrained_EEGMamba.pth",
)
RUN_INCLUDES = """\
*/
*.json
*.yaml
*.yml
*.csv
*.log
*.txt
*.md
*.png
figures/**
source.tar.gz
standardizer.npz
"""
RUN_EXCLUDES = """\
tensorboards/
*.pt
*.pth
*.ckpt
*.npy
*.npz
"""


AUTODL_CONFIG = ROOT / ".autodl/autodl.local.md"
AUTODL_TEMPLATE = ROOT / ".agents/autodl.example.md"


def autodl_config(path: Path = AUTODL_CONFIG) -> dict[str, str]:
    if not path.is_file():
        raise SystemExit(
            f"{path} not found; copy {AUTODL_TEMPLATE} to {path} and fill in the instance settings"
        )
    text = path.read_text()
    match = re.search(r"^##\s+(?:\d+\.\s+)?AutoDL\s*$", text, flags=re.MULTILINE)
    if not match:
        raise SystemExit(f"{path} has no 'AutoDL' section")
    config: dict[str, str] = {}
    for line in text[match.end():].splitlines():
        if line.startswith("## "):
            break
        line = line.strip()
        if line.startswith("- ") and ": " in line:
            key, value = line[2:].split(": ", 1)
            config[key.strip()] = value.strip()
    for key in ("instance_id", "ssh_alias", "data_dir"):
        if key not in config:
            raise SystemExit(f"AutoDL section is missing {key!r}")
    config["remote_root"] = f"{config['data_dir'].rstrip('/')}/eeg-mamba"
    return config


def ctl_path() -> Path:
    candidates = (
        ROOT / ".claude/skills/autodl-autogpu/scripts/ctl",
        Path.home() / ".claude/skills/autodl-autogpu/scripts/ctl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit("autodl-autogpu ctl not found; install the skill first")


def verify_instance(config: dict[str, str]) -> None:
    subprocess.run(
        [
            "bash",
            str(ctl_path()),
            "check",
            config["ssh_alias"],
            "--instance",
            config["instance_id"],
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print(f"instance verified: {config['ssh_alias']} -> {config['instance_id']}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_files(paths: tuple[str, ...]) -> list[Path]:
    files = []
    for name in paths:
        path = ROOT / name
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                file
                for file in sorted(path.rglob("*"))
                if file.is_file()
                and "__pycache__" not in file.parts
                and file.suffix != ".pyc"
                and file.name != ".DS_Store"
            )
    return sorted(set(files))


def manifest(paths: tuple[str, ...]) -> list[dict[str, object]]:
    return [
        {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in iter_files(paths)
    ]


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_source_state() -> dict[str, object]:
    status = git("status", "--porcelain")
    state = {
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "dirty_files": [] if not status else status.splitlines(),
        "source_paths": list(CODE_PATHS),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": hashlib.sha256(
            json.dumps(manifest(CODE_PATHS), sort_keys=True).encode()
        ).hexdigest(),
    }
    write_json(ROOT / ".source-state.json", state)
    return state


def add_dry_run(command: list[str]) -> list[str]:
    return [command[0], "-n", *command[1:]] if command[0] == "rsync" else command


def push(
    config: dict[str, str],
    local: str,
    remote: str,
    *,
    extra: list[str],
    dry_run: bool,
) -> None:
    command = ["rsync", "-a", *extra, local, f"{config['ssh_alias']}:{remote}"]
    print("+", shlex.join(command))
    subprocess.run(add_dry_run(command) if dry_run else command, check=True)


def pull(
    config: dict[str, str],
    remote: str,
    local: str,
    *,
    extra: list[str],
    dry_run: bool,
) -> None:
    command = ["rsync", "-a", *extra, f"{config['ssh_alias']}:{remote}", local]
    print("+", shlex.join(command))
    subprocess.run(add_dry_run(command) if dry_run else command, check=True)


def ssh(config: dict[str, str], command: str, *, dry_run: bool = False) -> str:
    full = ["ssh", config["ssh_alias"], command]
    print("+", shlex.join(full))
    if dry_run:
        return ""
    return subprocess.run(full, check=True, text=True, capture_output=True).stdout


def remote_dir_exists(config: dict[str, str], path: str) -> bool:
    return (
        subprocess.run(
            ["ssh", config["ssh_alias"], f"test -d {shlex.quote(path)}"], check=False
        ).returncode
        == 0
    )


def up(config: dict[str, str], dry_run: bool) -> None:
    verify_instance(config)
    state = write_source_state()
    remote = config["remote_root"]
    ssh(config, f"mkdir -p {shlex.quote(remote)}", dry_run=dry_run)
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as files:
        files.write("\n".join(CODE_PATHS) + "\n")
        files.flush()
        push(
            config,
            str(ROOT) + "/",
            remote + "/",
            extra=[
                "-r",
                f"--files-from={files.name}",
                "--exclude=__pycache__",
                "--exclude=*.pyc",
                "--exclude=.DS_Store",
            ],
            dry_run=dry_run,
        )
    push(
        config,
        str(ROOT / ".source-state.json"),
        remote + "/.source-state.json",
        extra=[],
        dry_run=dry_run,
    )
    print(
        f"code synced: commit={state['commit']} dirty={state['dirty']} "
        f"files={len(state['dirty_files'] or [])}"
    )


def data(config: dict[str, str], dry_run: bool, checksum: bool) -> None:
    verify_instance(config)
    missing = [name for name in DATA_PATHS if not (ROOT / name).exists()]
    if missing:
        raise SystemExit(f"missing local data: {', '.join(missing)}")
    remote = config["remote_root"]
    ssh(
        config,
        f"mkdir -p {shlex.quote(remote)}/data/processed {shlex.quote(remote)}/data/pretrained",
        dry_run=dry_run,
    )
    extra = ["--partial", "--progress"]
    if checksum:
        extra.append("--checksum")
    push(
        config,
        str(ROOT / "data/processed/deap"),
        f"{remote}/data/processed/",
        extra=extra,
        dry_run=dry_run,
    )
    push(
        config,
        str(ROOT / "data/pretrained/eegmamba"),
        f"{remote}/data/pretrained/",
        extra=extra,
        dry_run=dry_run,
    )
    record = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": manifest(DATA_PATHS),
    }
    local = ROOT / ".sync/data-manifest.json"
    write_json(local, record)
    ssh(config, f"mkdir -p {shlex.quote(remote)}/.sync", dry_run=dry_run)
    push(config, str(local), f"{remote}/.sync/data-manifest.json", extra=[], dry_run=dry_run)
    total = sum(item["bytes"] for item in record["files"])
    print(f"data synced: {len(record['files'])} files, {total / 2**30:.2f} GiB")


def locate_run(config: dict[str, str], run: str) -> str:
    """Return the remote path of a run, relative to the remote root."""
    root = config["remote_root"]
    candidates = [run if run.startswith("runs/") else f"runs/{run}"]
    if not run.startswith("runs/") and "/" not in run:
        found = ssh(
            config,
            f"cd {shlex.quote(root)} && find runs -mindepth 2 -maxdepth 2 -type d "
            f"-name {shlex.quote(run)} -print -quit",
        ).strip()
        if found:
            candidates.append(found)
    for relative in candidates:
        if remote_dir_exists(config, f"{root}/{relative}"):
            return relative
    raise SystemExit(f"remote run not found: {run}")


def weight_pointers(config: dict[str, str], run: str | None, dry_run: bool) -> None:
    remote = config["remote_root"]
    scope = shlex.quote(run) if run else "runs"
    find = (
        f"cd {shlex.quote(remote)} && find {scope} -type f "
        "\\( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' \\)"
    )
    sizes = {}
    for line in ssh(config, find + " -exec stat -c '%s %n' {} +", dry_run=dry_run).splitlines():
        size, path = line.split(" ", 1)
        sizes[path] = int(size)
    hashes = {}
    for line in ssh(config, find + " -exec sha256sum {} +", dry_run=dry_run).splitlines():
        digest, path = line.split(None, 1)
        hashes[path] = digest
    remote_runs = []
    if not run:
        found = ssh(
            config, f"cd {shlex.quote(remote)} && find runs -name config.json -printf '%h\\n'"
        )
        remote_runs = sorted(
            {line.strip() for line in found.splitlines() if line.strip()}, key=len, reverse=True
        )
    grouped: dict[str, tuple[str, list[dict[str, object]]]] = {}
    for path, digest in hashes.items():
        if run:
            relative = str(Path(path).relative_to(run))
            run_id = Path(run).name
            grouped.setdefault(run_id, (run, []))[1].append(
                {"path": relative, "bytes": sizes.get(path), "sha256": digest}
            )
        else:
            remote_rel = next(
                (candidate for candidate in remote_runs if path.startswith(candidate + "/")), None
            )
            if remote_rel is None:
                continue
            grouped.setdefault(remote_rel, (remote_rel, []))[1].append(
                {
                    "path": str(Path(path).relative_to(remote_rel)),
                    "bytes": sizes.get(path),
                    "sha256": digest,
                }
            )
    for run_id, (remote_rel, files) in grouped.items():
        local_run = f"runs/{Path(remote_rel).name}" if run else remote_rel
        target = ROOT / local_run / "weights.json"
        if dry_run:
            print(f"+ would write {target}")
            continue
        if not target.parent.is_dir():
            continue
        write_json(
            target,
            {
                "remote": f"{remote}/{remote_rel}",
                "note": "weights stay on the server; pull explicitly when needed",
                "files": sorted(files, key=lambda item: item["path"]),
            },
        )
        print(f"weight pointer: {target.relative_to(ROOT)} ({len(files)} files)")


def down(config: dict[str, str], dry_run: bool, run: str | None, skip_weights: bool) -> None:
    verify_instance(config)
    remote = config["remote_root"]
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    with (
        tempfile.NamedTemporaryFile("w", suffix=".include") as includes,
        tempfile.NamedTemporaryFile("w", suffix=".exclude") as excludes,
    ):
        includes.write(RUN_INCLUDES)
        includes.flush()
        excludes.write(RUN_EXCLUDES)
        excludes.flush()
        extra = [
            "--prune-empty-dirs",
            f"--include-from={includes.name}",
            f"--exclude-from={excludes.name}",
            "--exclude=*",
        ]
        remote_rel = locate_run(config, run) if run else None
        local_run = Path(remote_rel).name if remote_rel else None
        sources = [("runs", "runs")]
        if remote_dir_exists(config, f"{remote}/results"):
            sources.append(("results", "results"))
        for remote_dir, local_dir in sources:
            if run and remote_dir == "runs":
                source = f"{remote}/{remote_rel}/"
                destination = str(ROOT / "runs" / local_run) + "/"
                (ROOT / "runs" / local_run).mkdir(parents=True, exist_ok=True)
            else:
                source = f"{remote}/{remote_dir}/"
                destination = str(ROOT / local_dir) + "/"
            pull(config, source, destination, extra=extra, dry_run=dry_run)
    if not skip_weights:
        weight_pointers(config, remote_rel, dry_run)
    print("run records synced; weights and tensorboards were not pulled")


def run_files_at(root: Path) -> list[Path]:
    selected = []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.name == "weights.json":
            continue
        relative = file.relative_to(root)
        if "tensorboards" in relative.parts:
            continue
        if file.suffix in {".pt", ".pth", ".ckpt", ".npy"}:
            continue
        if file.suffix == ".npz" and file.name != "standardizer.npz":
            continue
        if file.name in {"source.tar.gz", "standardizer.npz"} or file.suffix in {
            ".json",
            ".yaml",
            ".yml",
            ".csv",
            ".log",
            ".txt",
            ".md",
            ".png",
        }:
            selected.append(file)
    return selected


def run_files(run: str) -> list[Path]:
    return run_files_at(ROOT / "runs" / run)


def remote_hashes(config: dict[str, str], paths: tuple[str, ...] | list[str]) -> dict[str, str]:
    filenames = " ".join(shlex.quote(str(path)) for path in paths)
    output = ssh(config, f"cd {shlex.quote(config['remote_root'])} && sha256sum {filenames}")
    hashes = {}
    for line in output.splitlines():
        digest, path = line.split(None, 1)
        hashes[path.removeprefix("./")] = digest
    return hashes


def verify(config: dict[str, str], scope: str, run: str | None) -> None:
    verify_instance(config)
    if scope == "code":
        local = manifest(CODE_PATHS)
        output = ssh(
            config,
            f"cd {shlex.quote(config['remote_root'])} && "
            "find src scripts configs tools tests -type f "
            "! -path '*/__pycache__/*' ! -name '*.pyc' -exec sha256sum {} + ; "
            "sha256sum pyproject.toml uv.lock .python-version",
        )
        remote = {}
        for line in output.splitlines():
            digest, path = line.split(None, 1)
            remote[path.removeprefix("./")] = digest
    elif scope == "data":
        local = manifest(DATA_FILES)
        remote = remote_hashes(config, DATA_FILES)
    elif scope == "run" and run:
        remote_rel = locate_run(config, run)
        local_run = Path(remote_rel).name
        nested = ROOT / remote_rel
        root = nested if nested.is_dir() else ROOT / "runs" / local_run
        files = run_files_at(root)
        if not files:
            raise SystemExit(f"no local files to verify for run {local_run}")
        relative = [str(file.relative_to(root)) for file in files]
        local = [
            {
                "path": path,
                "sha256": sha256_file(root / path),
                "bytes": (root / path).stat().st_size,
            }
            for path in relative
        ]
        remote = remote_hashes(config, [f"{remote_rel}/{path}" for path in relative])
        remote = {path.removeprefix(f"{remote_rel}/"): digest for path, digest in remote.items()}
    else:
        raise SystemExit("verify needs --scope code|data, or --scope run with --run")
    mismatches = [item["path"] for item in local if remote.get(item["path"]) != item["sha256"]]
    print(f"{scope}: {len(local)} local files, {len(remote)} remote files")
    if mismatches:
        print("SHA-256 mismatch:")
        for path in mismatches:
            print(f"  {path}")
        raise SystemExit(1)
    print("SHA-256 OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("up", "data", "down", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dry-run", action="store_true")
        if name == "data":
            cmd.add_argument("--checksum", action="store_true")
        if name == "down":
            cmd.add_argument("--run")
            cmd.add_argument("--skip-weights", action="store_true")
        if name == "verify":
            cmd.add_argument("--scope", choices=("code", "data", "run"), required=True)
            cmd.add_argument("--run")
    args = parser.parse_args()
    config = autodl_config()
    if args.command == "up":
        up(config, args.dry_run)
    elif args.command == "data":
        data(config, args.dry_run, args.checksum)
    elif args.command == "down":
        down(config, args.dry_run, args.run, args.skip_weights)
    elif args.command == "verify":
        if args.scope == "run" and not args.run:
            parser.error("--scope run requires --run")
        verify(config, args.scope, args.run)


if __name__ == "__main__":
    main()
