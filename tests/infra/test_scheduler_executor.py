from __future__ import annotations

from pathlib import Path

from src.common.scheduler.executor import _expand_scheduler_vars


def test_expands_only_scheduler_placeholders() -> None:
    job_dir = Path("/state/jobs/job-1/attempt-1")
    output_dir = job_dir / "output"

    expanded = _expand_scheduler_vars(
        "--out=$SCHEDULER_OUTPUT_DIR --job=${SCHEDULER_JOB_ID} --home=$HOME",
        "job-1",
        job_dir,
        output_dir,
    )

    assert f"--out={output_dir}" in expanded
    assert "--job=job-1" in expanded
    assert "--home=$HOME" in expanded
