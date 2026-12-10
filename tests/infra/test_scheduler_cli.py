from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from src.common.scheduler.artifacts import verify_manifest
from src.common.scheduler.cli import main
from src.common.scheduler.store import Store

ROOT = Path(__file__).resolve().parents[2]


def write_config(tmp_path: Path, cores: int = 2) -> Path:
    config = tmp_path / "scheduler.yaml"
    config.write_text(
        f"""
state_dir: {tmp_path / "state"}
poll_seconds: 0.01
resources:
  cpu_cores: {cores}
  gpus: []
  memory_headroom_mb: 0
telemetry:
  interval_seconds: 0.01
  backend: nvidia-smi
mps:
  enabled: false
""",
        encoding="utf-8",
    )
    return config


def submit(
    config: Path, state: Path, *command: str, name: str = "job", walltime: int = 30
) -> str:
    result = main(
        [
            "--config",
            str(config),
            "--state-dir",
            str(state),
            "submit",
            "--name",
            name,
            "--cpu-threads",
            "1",
            "--walltime",
            str(walltime),
            *command,
        ]
    )
    assert result == 0
    store = Store(state / "scheduler.sqlite3")
    try:
        jobs = store.list_jobs()
    finally:
        store.close()
    return jobs[-1].id


def test_submit_run_drain_and_manifest(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(
        config,
        state,
        "--",
        "sh",
        "-c",
        'echo hello > "$SCHEDULER_OUTPUT_DIR/hello.txt"',
        name="echo",
    )

    assert main(["--config", str(config), "--state-dir", str(state), "run", "--drain"]) == 0

    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job is not None
    assert job.state == "completed"
    assert job.exit_code == 0
    assert job.metrics["artifact_files"] == 1

    attempt_dir = job.attempt_dir
    assert (attempt_dir / "stdout.log").exists()
    assert (attempt_dir / "metrics.json").exists()
    assert (attempt_dir / "manifest.json").exists()
    assert (attempt_dir / "output" / "hello.txt").read_text(encoding="utf-8") == "hello\n"
    assert verify_manifest(attempt_dir / "manifest.json", attempt_dir / "output")["ok"]


def test_failed_job_is_recorded(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(config, state, "--", "sh", "-c", "echo boom >&2; exit 3", name="fail")

    assert main(["--config", str(config), "--state-dir", str(state), "run", "--drain"]) == 0

    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job is not None
    assert job.state == "failed"
    assert job.exit_code == 3
    assert "boom" in (job.attempt_dir / "stderr.log").read_text(encoding="utf-8")


def test_report_and_stats_json(tmp_path: Path, capsys) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    submit(config, state, "--", "sh", "-c", "true", name="quick")
    assert main(["--config", str(config), "--state-dir", str(state), "run", "--drain"]) == 0
    capsys.readouterr()

    assert main(["--config", str(config), "--state-dir", str(state), "stats", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["finished"] == 1

    assert main(["--config", str(config), "--state-dir", str(state), "report", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["by_name"]["quick"]["runs"] == 1


def test_walltime_kills_job(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(
        config,
        state,
        "--",
        "sh",
        "-c",
        "sleep 10",
        name="slow",
        walltime=1,
    )

    assert main(["--config", str(config), "--state-dir", str(state), "run", "--drain"]) == 0
    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job is not None
    assert job.state == "timeout"


def test_preempt_queued_job_raises_priority(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(config, state, "--", "sh", "-c", "true", name="urgent")

    assert main(["--config", str(config), "--state-dir", str(state), "preempt", job_id]) == 0
    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job.state == "queued"
    assert job.spec.priority == 100


def start_daemon(config: Path, state: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.common.scheduler",
            "--config",
            str(config),
            "--state-dir",
            str(state),
            "run",
            "--drain",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_for_state(
    state: Path, job_id: str, expected: set[str], timeout: float = 15.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        store = Store(state / "scheduler.sqlite3")
        try:
            job = store.get(job_id)
        finally:
            store.close()
        if job is not None and job.state in expected:
            return
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never reached {expected}")


def test_cancel_running_job(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(config, state, "--", "sh", "-c", "sleep 30", name="cancel-me")
    daemon = start_daemon(config, state)
    try:
        wait_for_state(state, job_id, {"running"})
        assert main(["--config", str(config), "--state-dir", str(state), "cancel", job_id]) == 0
        assert daemon.wait(timeout=20) == 0
    finally:
        if daemon.poll() is None:
            daemon.kill()
    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job.state == "canceled"


def test_preempt_running_job_requeues_and_completes(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    state = tmp_path / "state"
    job_id = submit(config, state, "--", "sh", "-c", "sleep 2", name="preempt-me")
    daemon = start_daemon(config, state)
    try:
        wait_for_state(state, job_id, {"running"})
        assert main(["--config", str(config), "--state-dir", str(state), "preempt", job_id]) == 0
        assert daemon.wait(timeout=30) == 0
    finally:
        if daemon.poll() is None:
            daemon.kill()
    store = Store(state / "scheduler.sqlite3")
    try:
        job = store.get(job_id)
    finally:
        store.close()
    assert job.state == "completed"
    assert job.attempts == 2
    assert job.spec.priority == 100
