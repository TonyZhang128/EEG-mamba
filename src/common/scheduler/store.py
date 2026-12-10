"""SQLite-backed persistent job queue and event log."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterable
from pathlib import Path

from src.common.scheduler.models import ACTIVE_STATES, TERMINAL_STATES, Job, JobSpec

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    command TEXT NOT NULL,
    cwd TEXT,
    env TEXT NOT NULL,
    gpu_count INTEGER NOT NULL,
    gpu_mem_mb INTEGER NOT NULL,
    cpu_threads INTEGER NOT NULL,
    walltime_sec INTEGER NOT NULL,
    priority INTEGER NOT NULL,
    batch TEXT NOT NULL,
    artifact_dir TEXT,
    state TEXT NOT NULL,
    reason TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    queued_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL,
    pid INTEGER,
    gpu_ids TEXT NOT NULL DEFAULT '[]',
    cpu_cores TEXT NOT NULL DEFAULT '[]',
    exit_code INTEGER,
    job_dir TEXT NOT NULL,
    metrics TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    at REAL NOT NULL,
    event TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS jobs_batch ON jobs(batch);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, seq);
"""


def _pid_alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


class Store:
    """One scheduler database. Each process should own its own Store."""

    def __init__(self, path: Path):
        self.path = path
        self.jobs_dir = path.parent / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def submit(self, spec: JobSpec) -> Job:
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        now = time.time()
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO jobs (
                    id, name, command, cwd, env, gpu_count, gpu_mem_mb,
                    cpu_threads, walltime_sec, priority, batch, artifact_dir,
                    state, attempts, created_at, queued_at, job_dir
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?, ?)
                """,
                (
                    job_id,
                    spec.name,
                    json.dumps(list(spec.command)),
                    spec.cwd,
                    json.dumps(spec.env, sort_keys=True),
                    spec.gpu_count,
                    spec.gpu_mem_mb,
                    spec.cpu_threads,
                    spec.walltime_sec,
                    spec.priority,
                    spec.batch,
                    spec.artifact_dir,
                    now,
                    now,
                    str(job_dir),
                ),
            )
            self._event(job_id, "submitted", {"name": spec.name, "batch": spec.batch})
            self._conn.commit()
        job = self.get(job_id)
        if job is None:
            raise RuntimeError("submitted job disappeared")
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return None if row is None else self._row_to_job(row)

    def list_jobs(
        self,
        states: Iterable[str] | None = None,
        batch: str | None = None,
        limit: int | None = None,
    ) -> list[Job]:
        clauses: list[str] = []
        params: list[object] = []
        states_list = list(states) if states is not None else None
        if states_list:
            clauses.append(f"state IN ({','.join('?' for _ in states_list)})")
            params.extend(states_list)
        if batch is not None:
            clauses.append("batch = ?")
            params.append(batch)
        query = "SELECT * FROM jobs"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_job(row) for row in rows]

    def queued_jobs(self) -> list[Job]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE state = 'queued' "
                "ORDER BY priority DESC, created_at ASC"
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def active_jobs(self) -> list[Job]:
        placeholders = ",".join("?" for _ in ACTIVE_STATES)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({placeholders})",
                tuple(ACTIVE_STATES),
            ).fetchall()
        return [self._row_to_job(row) for row in rows]

    def start_job(
        self,
        job_id: str,
        pid: int,
        gpu_ids: tuple[str, ...],
        cpu_cores: tuple[int, ...],
    ) -> Job:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs SET state = 'running', attempts = attempts + 1,
                    started_at = ?, finished_at = NULL, pid = ?, gpu_ids = ?,
                    cpu_cores = ?, exit_code = NULL, reason = NULL
                WHERE id = ?
                """,
                (now, pid, json.dumps(list(gpu_ids)), json.dumps(list(cpu_cores)), job_id),
            )
            self._event(job_id, "started", {"pid": pid, "gpu_ids": list(gpu_ids)})
            self._conn.commit()
        job = self.get(job_id)
        if job is None:
            raise RuntimeError(f"job {job_id} disappeared after start")
        return job

    def finish_job(
        self,
        job_id: str,
        state: str,
        exit_code: int | None,
        metrics: dict | None = None,
        reason: str | None = None,
    ) -> None:
        if state not in TERMINAL_STATES:
            raise ValueError(f"not a terminal state: {state}")
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE jobs SET state = ?, finished_at = ?, exit_code = ?,
                    metrics = ?, reason = ?
                WHERE id = ?
                """,
                (
                    state,
                    now,
                    exit_code,
                    json.dumps(metrics or {}, sort_keys=True),
                    reason,
                    job_id,
                ),
            )
            self._event(job_id, state, {"exit_code": exit_code, "reason": reason})
            self._conn.commit()

    def set_state(self, job_id: str, state: str, reason: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET state = ?, reason = ? WHERE id = ?",
                (state, reason, job_id),
            )
            self._event(job_id, state, {"reason": reason})
            self._conn.commit()

    def set_priority(self, job_id: str, priority: int) -> Job | None:
        with self._lock:
            self._conn.execute("UPDATE jobs SET priority = ? WHERE id = ?", (priority, job_id))
            self._event(job_id, "priority", {"priority": priority})
            self._conn.commit()
        return self.get(job_id)

    def request_cancel(self, job_id: str, reason: str = "canceled") -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        if job.state == "queued":
            self.finish_job(job_id, "canceled", exit_code=None, reason="canceled before start")
        elif job.state in ACTIVE_STATES and job.state != "canceling":
            self.set_state(job_id, "canceling", reason=reason)
        return self.get(job_id)

    def preempt_job(self, job_id: str, priority: int = 100) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        if job.state == "queued":
            return self.set_priority(job_id, priority)
        if job.state == "running":
            self.set_state(job_id, "preempting", reason="preempted")
        return self.get(job_id)

    def requeue(self, job_id: str, priority: int | None = None) -> Job | None:
        now = time.time()
        with self._lock:
            if priority is None:
                self._conn.execute(
                    """
                    UPDATE jobs SET state = 'queued', queued_at = ?, started_at = NULL,
                        finished_at = NULL, pid = NULL, gpu_ids = '[]', cpu_cores = '[]',
                        exit_code = NULL, reason = NULL, metrics = '{}'
                    WHERE id = ?
                    """,
                    (now, job_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE jobs SET state = 'queued', queued_at = ?, started_at = NULL,
                        finished_at = NULL, pid = NULL, gpu_ids = '[]', cpu_cores = '[]',
                        exit_code = NULL, reason = NULL, metrics = '{}', priority = ?
                    WHERE id = ?
                    """,
                    (now, priority, job_id),
                )
            self._event(job_id, "requeued", {"priority": priority})
            self._conn.commit()
        return self.get(job_id)

    def retry(self, job_id: str, priority: int | None = None) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        if job.state not in TERMINAL_STATES:
            raise ValueError(f"only terminal jobs can be retried, got {job.state}")
        return self.requeue(job_id, priority=priority)

    def recover(self) -> list[dict]:
        """Reconcile jobs left active by a previous scheduler process."""
        recovered: list[dict] = []
        for job in self.active_jobs():
            alive = _pid_alive(job.pid)
            if job.state == "preempting":
                if alive:
                    continue
                self.requeue(job.id, priority=max(job.spec.priority, 100))
                recovered.append({"id": job.id, "action": "requeued"})
            elif job.state == "canceling":
                if alive:
                    continue
                self.finish_job(
                    job.id, "canceled", exit_code=None, reason="canceled while scheduler was down"
                )
                recovered.append({"id": job.id, "action": "canceled"})
            else:
                if alive:
                    self.set_state(
                        job.id, "orphaned", reason="scheduler restarted; process still running"
                    )
                    recovered.append({"id": job.id, "action": "orphaned"})
                else:
                    self.finish_job(
                        job.id, "failed", exit_code=None, reason="scheduler restarted; process missing"
                    )
                    recovered.append({"id": job.id, "action": "failed"})
        return recovered

    def events(self, job_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT at, event, detail FROM events WHERE job_id = ? ORDER BY seq",
                (job_id,),
            ).fetchall()
        return [
            {
                "at": row["at"],
                "event": row["event"],
                "detail": None if row["detail"] is None else json.loads(row["detail"]),
            }
            for row in rows
        ]

    def stats(self, batch: str | None = None) -> dict:
        jobs = self.list_jobs(batch=batch)
        finished = [job for job in jobs if job.finished_at is not None]
        jcts = [job.finished_at - job.created_at for job in finished]
        makespan = (
            max(job.finished_at for job in finished) - min(job.created_at for job in finished)
            if finished
            else None
        )
        counts: dict[str, int] = {}
        for job in jobs:
            counts[job.state] = counts.get(job.state, 0) + 1
        return {
            "batch": batch,
            "total": len(jobs),
            "states": counts,
            "finished": len(finished),
            "makespan_sec": makespan,
            "avg_jct_sec": (sum(jcts) / len(jcts)) if jcts else None,
            "p95_jct_sec": _p95(jcts),
            "throughput_jobs_per_hour": (
                len(finished) / makespan * 3600 if makespan and makespan > 0 else None
            ),
        }

    def _event(self, job_id: str, event: str, detail: dict | None) -> None:
        self._conn.execute(
            "INSERT INTO events (job_id, at, event, detail) VALUES (?, ?, ?, ?)",
            (job_id, time.time(), event, None if detail is None else json.dumps(detail)),
        )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> Job:
        spec = JobSpec(
            name=row["name"],
            command=tuple(json.loads(row["command"])),
            cpu_threads=row["cpu_threads"],
            walltime_sec=row["walltime_sec"],
            gpu_count=row["gpu_count"],
            gpu_mem_mb=row["gpu_mem_mb"],
            priority=row["priority"],
            batch=row["batch"],
            cwd=row["cwd"],
            env=dict(json.loads(row["env"])),
            artifact_dir=row["artifact_dir"],
        )
        return Job(
            id=row["id"],
            spec=spec,
            state=row["state"],
            reason=row["reason"],
            attempts=row["attempts"],
            created_at=row["created_at"],
            queued_at=row["queued_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            pid=row["pid"],
            gpu_ids=tuple(json.loads(row["gpu_ids"])),
            cpu_cores=tuple(json.loads(row["cpu_cores"])),
            exit_code=row["exit_code"],
            job_dir=row["job_dir"],
            metrics=dict(json.loads(row["metrics"])),
        )
