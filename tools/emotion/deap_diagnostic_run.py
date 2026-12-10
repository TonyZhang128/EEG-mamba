"""Local provenance for EXP-002 analysis suites. Run from the repository root."""

import argparse
import json
import platform
import shutil
import sys
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from src.common.utils.env import collect_env, sha256, snapshot_source

ARCHIVE = Path("runs/exp-001-v2-cuda")
CACHE = Path("data/processed/deap")
OUTPUT = Path("runs/exp-002")


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def fingerprints():
    return {p.name: sha256(p) for p in CACHE.iterdir() if p.is_file()}


@contextmanager
def recording(stage, config, *, output_root=OUTPUT):
    run = output_root / f"{datetime.now():%Y%m%d-%H%M%S}_{stage}_{uuid4().hex[:8]}"
    run.mkdir(parents=True)
    print(run, flush=True)
    try:
        dump(run / "config.json", {"stage": stage, "argv": sys.argv, **config})
        dump(
            run / "env.json",
            {
                **collect_env(),
                "cpu": platform.processor(),
                "packages": {
                    p: version(p) for p in ["scikit-learn", "scipy", "pandas", "braindecode"]
                },
            },
        )
        dump(run / "data.json", fingerprints())
        shutil.copyfile("configs/emotion/deap.yaml", run / "deap.yaml")
        snapshot_source(run / "source.tar.gz")
        with (
            (run / "run.log").open("w", buffering=1) as log,
            redirect_stdout(log),
            redirect_stderr(log),
        ):
            yield run
        dump(run / "status.json", {"status": "completed"})
    except BaseException:
        (run / "error.log").write_text(traceback.format_exc())
        dump(run / "status.json", {"status": "failed"})
        raise
    finally:
        manifest = {
            str(p.relative_to(run)): sha256(p) for p in sorted(run.rglob("*")) if p.is_file()
        }
        dump(run / "sha256.json", manifest)
        verify(run)


def verify(run):
    manifest_path = run / "sha256.json"
    manifest = load(manifest_path)
    files = {str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and p != manifest_path}
    if files != set(manifest):
        raise OSError(f"Manifest coverage mismatch in {run}: {sorted(files ^ set(manifest))}")
    for name, expected in manifest.items():
        if sha256(run / name) != expected:
            raise OSError(f"Digest mismatch: {run / name}")
    return len(manifest)


def references():
    for path in sorted(ARCHIVE.glob("*/summary.json")):
        s = load(path)
        if s["status"] == "completed" and s["variant"] == "baseline" and not s["smoke"]:
            yield path.parent, s


def indices(rows):
    return [((int(r["subject"][1:]) - 1), r["trial_index"]) for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify all files in local DEAP Run manifests.")
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    total = sum(verify(run) for run in args.runs)
    print(f"Verified {total} files in {len(args.runs)} Runs.")
