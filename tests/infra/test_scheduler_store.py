from __future__ import annotations

import time
from pathlib import Path

from src.common.scheduler.models import JobSpec
from src.common.scheduler.store import Store


def spec(name: str = "demo") -> JobSpec:
    return JobSpec(
        name=name,
        command=("sh", "-c", "true"),
        cpu_threads=1,
        walltime_sec=30,
        batch="test",
        env={"FOO": "bar"},
    )


def test_submit_get_and_events(tmp_path: Path) -> None:
    store = Store(tmp_path / "scheduler.sqlite3")
    job = store.submit(spec())

    assert job.state == "queued"
    assert job.spec.command == ("sh", "-c", "true")
    assert job.spec.env == {"FOO": "bar"}
    assert store.get(job.id).spec.name == "demo"
    assert [event["event"] for event in store.events(job.id)] == ["submitted"]
    store.close()


def test_start_finish_and_stats(tmp_path: Path) -> None:
    store = Store(tmp_path / "scheduler.sqlite3")
    job = store.submit(spec())

    started = store.start_job(job.id, pid=123, gpu_ids=("0",), cpu_cores=(0,))
    assert started.state == "running"
    assert started.attempts == 1
    assert started.gpu_ids == ("0",)

    time.sleep(0.01)
    store.finish_job(job.id, "completed", exit_code=0, metrics={"actual_sec": 0.01})
    finished = store.get(job.id)
    assert finished.state == "completed"
    assert finished.exit_code == 0
    assert finished.metrics["actual_sec"] == 0.01

    stats = store.stats(batch="test")
    assert stats["total"] == 1
    assert stats["finished"] == 1
    assert stats["makespan_sec"] is not None
    assert stats["avg_jct_sec"] is not None
    store.close()


def test_retry_requeues_terminal_job(tmp_path: Path) -> None:
    store = Store(tmp_path / "scheduler.sqlite3")
    job = store.submit(spec())
    store.start_job(job.id, pid=123, gpu_ids=(), cpu_cores=(0,))
    store.finish_job(job.id, "failed", exit_code=2)

    retried = store.retry(job.id, priority=5)
    assert retried.state == "queued"
    assert retried.spec.priority == 5
    assert retried.attempts == 1
    assert retried.exit_code is None
    store.close()


def test_cancel_queued_job(tmp_path: Path) -> None:
    store = Store(tmp_path / "scheduler.sqlite3")
    job = store.submit(spec())

    canceled = store.request_cancel(job.id)
    assert canceled.state == "canceled"
    assert canceled.finished_at is not None
    store.close()


def test_recover_dead_running_job(tmp_path: Path) -> None:
    store = Store(tmp_path / "scheduler.sqlite3")
    job = store.submit(spec())
    store.start_job(job.id, pid=99999999, gpu_ids=(), cpu_cores=(0,))

    recovered = store.recover()
    assert recovered == [{"id": job.id, "action": "failed"}]
    assert store.get(job.id).state == "failed"
    store.close()
