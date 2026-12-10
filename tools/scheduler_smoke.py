"""End-to-end smoke test for the single-node GPU scheduler.

Runs CPU jobs everywhere. ``--fake-gpu`` checks GPU placement and MPS/CUDA
environment injection without hardware. ``--gpu`` additionally runs two real
CUDA jobs and verifies they overlap in wall time.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.scheduler.artifacts import verify_manifest  # noqa: E402
from src.common.scheduler.store import Store  # noqa: E402

CPU_WORKER = """
import os, pathlib, time
out = pathlib.Path(os.environ["SCHEDULER_OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
(out / "start").write_text(str(time.time()))
time.sleep(1.0)
(out / "end").write_text(str(time.time()))
"""

FAKE_GPU_WORKER = """
import os, pathlib, time
out = pathlib.Path(os.environ["SCHEDULER_OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
(out / "cuda_visible_devices").write_text(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
(out / "mps_thread_pct").write_text(
    os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")
)
(out / "start").write_text(str(time.time()))
time.sleep(1.0)
(out / "end").write_text(str(time.time()))
"""

GPU_WORKER = """
import os, pathlib, time
import torch
out = pathlib.Path(os.environ["SCHEDULER_OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
(out / "start").write_text(str(time.time()))
torch.cuda.init()
x = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
x.zero_()
torch.cuda.synchronize()
del x
time.sleep(2.0)
(out / "end").write_text(str(time.time()))
"""


def write_config(
    path: Path,
    state: Path,
    gpus: str | list[dict],
    cores: int,
    mps: bool,
) -> None:
    resources: dict = {
        "cpu_cores": cores,
        "memory_headroom_mb": 512,
    }
    if gpus == "auto":
        resources["gpus"] = "auto"
    else:
        resources["gpus"] = gpus
    data = {
        "state_dir": str(state),
        "poll_seconds": 0.05,
        "resources": resources,
        "telemetry": {"interval_seconds": 0.1, "backend": "auto"},
        "mps": {
            "enabled": mps,
            "active_thread_percentage": 50 if mps else None,
        },
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def cli(config: Path, state: Path, *args: str) -> subprocess.CompletedProcess:
    command = [
        sys.executable,
        "-m",
        "src.common.scheduler",
        "--config",
        str(config),
        "--state-dir",
        str(state),
        *args,
    ]
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)


def submit(
    config: Path,
    state: Path,
    *,
    name: str,
    code: str,
    gpu: bool,
    walltime: int,
    batch: str,
) -> str:
    args = [
        "submit",
        "--name",
        name,
        "--batch",
        batch,
        "--cpu-threads",
        "1",
        "--walltime",
        str(walltime),
    ]
    if gpu:
        args.extend(["--gpu-count", "1", "--gpu-mem-mb", "1024"])
    result = cli(config, state, *args, "--", sys.executable, "-c", code)
    if result.returncode != 0:
        raise RuntimeError(f"submit failed: {result.stderr or result.stdout}")
    return result.stdout.strip().splitlines()[-1]


def run_batch(config: Path, state: Path, batch: str) -> dict:
    result = cli(config, state, "run", "--drain")
    if result.returncode != 0:
        raise RuntimeError(f"run failed: {result.stderr or result.stdout}")
    store = Store(state / "scheduler.sqlite3")
    try:
        jobs = store.list_jobs(batch=batch)
    finally:
        store.close()
    records = []
    for job in jobs:
        attempt = Path(job.job_dir) / f"attempt-{max(job.attempts, 1)}"
        output = attempt / "output"
        record = {
            "id": job.id,
            "name": job.spec.name,
            "state": job.state,
            "exit_code": job.exit_code,
            "gpu_ids": list(job.gpu_ids),
            "attempt_dir": str(attempt),
            "metrics": job.metrics,
        }
        if (output / "start").exists() and (output / "end").exists():
            record["start"] = float((output / "start").read_text())
            record["end"] = float((output / "end").read_text())
        for name in ("cuda_visible_devices", "mps_thread_pct"):
            path = output / name
            if path.exists():
                record[name] = path.read_text().strip()
        manifest = attempt / "manifest.json"
        if manifest.exists():
            record["manifest_ok"] = verify_manifest(manifest, output)["ok"]
        records.append(record)
    return {"jobs": records}


def overlap(records: list[dict]) -> bool:
    if len(records) < 2 or any("start" not in record for record in records):
        return False
    first, second = records[0], records[1]
    return max(first["start"], second["start"]) < min(first["end"], second["end"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fake-gpu",
        action="store_true",
        help="check GPU placement and environment without a physical GPU",
    )
    parser.add_argument("--gpu", action="store_true", help="also run two real GPU jobs")
    parser.add_argument("--keep", action="store_true", help="keep the temporary state dir")
    args = parser.parse_args()

    cores = min(4, os.cpu_count() or 1)
    if cores < 2:
        raise SystemExit("smoke test needs at least 2 CPU cores")
    with tempfile.TemporaryDirectory(prefix="scheduler-smoke-") as tmp:
        base = Path(tmp)
        state = base / "state"
        config = base / "scheduler.yaml"
        write_config(config, state, "auto", cores, mps=args.gpu)

        doctor = cli(config, state, "doctor")
        if doctor.returncode != 0:
            raise RuntimeError(f"doctor failed: {doctor.stderr or doctor.stdout}")
        doctor_data = json.loads(doctor.stdout)

        cpu_batch = "smoke-cpu"
        for index in range(2):
            submit(
                config,
                state,
                name=f"cpu-{index}",
                code=CPU_WORKER,
                gpu=False,
                walltime=30,
                batch=cpu_batch,
            )
        cpu_result = run_batch(config, state, cpu_batch)
        cpu_states = [job["state"] for job in cpu_result["jobs"]]
        if cpu_states != ["completed", "completed"]:
            raise RuntimeError(f"CPU jobs did not complete: {cpu_result}")
        if not all(job.get("manifest_ok") for job in cpu_result["jobs"]):
            raise RuntimeError(f"CPU manifest verification failed: {cpu_result}")
        if not overlap(cpu_result["jobs"]):
            raise RuntimeError(f"CPU jobs did not overlap: {cpu_result}")

        summary = {
            "platform": sys.platform,
            "cpu_cores": cores,
            "doctor": doctor_data,
            "cpu": {"overlap": True, **cpu_result},
        }

        if args.fake_gpu:
            fake_state = base / "fake-state"
            fake_config = base / "fake-scheduler.yaml"
            write_config(
                fake_config,
                fake_state,
                [{"id": "0", "memory_mb": 24000, "mps": True, "max_jobs": 2}],
                cores,
                mps=True,
            )
            fake_batch = "smoke-fake-gpu"
            for index in range(2):
                submit(
                    fake_config,
                    fake_state,
                    name=f"fake-gpu-{index}",
                    code=FAKE_GPU_WORKER,
                    gpu=True,
                    walltime=30,
                    batch=fake_batch,
                )
            fake_result = run_batch(fake_config, fake_state, fake_batch)
            fake_states = [job["state"] for job in fake_result["jobs"]]
            if fake_states != ["completed", "completed"]:
                raise RuntimeError(f"fake GPU jobs did not complete: {fake_result}")
            if not overlap(fake_result["jobs"]):
                raise RuntimeError(f"fake GPU jobs did not overlap: {fake_result}")
            for job in fake_result["jobs"]:
                if job["cuda_visible_devices"] != "0":
                    raise RuntimeError(f"unexpected CUDA_VISIBLE_DEVICES: {job}")
                if job["mps_thread_pct"] != "50":
                    raise RuntimeError(f"unexpected MPS percentage: {job}")
            summary["fake_gpu"] = {"overlap": True, **fake_result}

        if args.gpu:
            if not doctor_data["gpus"]:
                raise RuntimeError("no GPU detected; remove --gpu or check nvidia-smi")
            gpu_batch = "smoke-gpu"
            for index in range(2):
                submit(
                    config,
                    state,
                    name=f"gpu-{index}",
                    code=GPU_WORKER,
                    gpu=True,
                    walltime=90,
                    batch=gpu_batch,
                )
            gpu_result = run_batch(config, state, gpu_batch)
            gpu_states = [job["state"] for job in gpu_result["jobs"]]
            if gpu_states != ["completed", "completed"]:
                raise RuntimeError(f"GPU jobs did not complete: {gpu_result}")
            if not all(job.get("manifest_ok") for job in gpu_result["jobs"]):
                raise RuntimeError(f"GPU manifest verification failed: {gpu_result}")
            if not overlap(gpu_result["jobs"]):
                raise RuntimeError(f"GPU jobs did not overlap: {gpu_result}")
            gpu_ids = {tuple(job["gpu_ids"]) for job in gpu_result["jobs"]}
            summary["gpu"] = {
                "overlap": True,
                "gpu_ids": [list(ids) for ids in gpu_ids],
                **gpu_result,
            }

        print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))
        if args.keep:
            kept = Path.cwd() / "scheduler-smoke-state"
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(base / "state", kept)
            print(f"state copied to {kept}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
