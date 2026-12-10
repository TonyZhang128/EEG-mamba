from __future__ import annotations

from src.common.scheduler.models import GpuSpec, Job, JobSpec, MigSpec, Resources
from src.common.scheduler.policy import plan


def job(
    name: str,
    *,
    walltime: int,
    gpu_mem: int = 0,
    cpu: int = 1,
    gpu_count: int = 0,
    priority: int = 0,
    created: float = 0.0,
) -> Job:
    return Job(
        id=f"job-{name}",
        spec=JobSpec(
            name=name,
            command=("true",),
            cpu_threads=cpu,
            walltime_sec=walltime,
            gpu_count=gpu_count,
            gpu_mem_mb=gpu_mem,
            priority=priority,
        ),
        state="queued",
        attempts=0,
        created_at=created,
        queued_at=created,
        job_dir=f"/tmp/{name}",
    )


def test_lpt_places_long_job_first_then_backfills() -> None:
    resources = Resources(
        cpu_cores=6,
        gpus=(
            GpuSpec("0", 1000, mps=True, max_jobs=2),
            GpuSpec("1", 1000, mps=True, max_jobs=2),
        ),
    )
    long_job = job("long", walltime=100, gpu_mem=600, cpu=2, gpu_count=1, created=1)
    medium = job("medium", walltime=20, gpu_mem=300, cpu=2, gpu_count=1, created=2)
    short = job("short", walltime=5, gpu_mem=300, cpu=2, gpu_count=1, created=3)

    decisions = plan([short, medium, long_job], resources, [], headroom_mb=0)

    assert [decision[0].spec.name for decision in decisions] == ["long", "medium", "short"]
    assert decisions[0][1].gpu_ids == ("0",)
    assert decisions[1][1].gpu_ids == ("0",)
    assert decisions[2][1].gpu_ids == ("1",)


def test_non_mps_gpu_allows_only_one_job() -> None:
    resources = Resources(cpu_cores=4, gpus=(GpuSpec("0", 1000), GpuSpec("1", 1000)))
    first = job("a", walltime=10, gpu_mem=100, gpu_count=1, created=1)
    second = job("b", walltime=1, gpu_mem=100, gpu_count=1, created=2)

    decisions = plan([first, second], resources, [], headroom_mb=0)

    assert len(decisions) == 2
    assert decisions[0][1].gpu_ids != decisions[1][1].gpu_ids


def test_memory_headroom_blocks_large_job() -> None:
    resources = Resources(cpu_cores=4, gpus=(GpuSpec("0", 1000),))
    too_large = job("large", walltime=10, gpu_mem=600, gpu_count=1)
    fits = job("fits", walltime=1, gpu_mem=400, gpu_count=1)

    assert plan([too_large], resources, [], headroom_mb=500) == []
    decisions = plan([fits], resources, [], headroom_mb=500)
    assert len(decisions) == 1


def test_cpu_limit_blocks_second_job() -> None:
    resources = Resources(cpu_cores=2, gpus=())
    first = job("a", walltime=10, cpu=2, created=1)
    second = job("b", walltime=1, cpu=2, created=2)

    decisions = plan([first, second], resources, [], headroom_mb=0)

    assert [decision[0].spec.name for decision in decisions] == ["a"]


def test_priority_beats_walltime() -> None:
    resources = Resources(cpu_cores=2, gpus=())
    long_low = job("long-low", walltime=100, cpu=2, priority=0, created=1)
    short_high = job("short-high", walltime=1, cpu=2, priority=10, created=2)

    decisions = plan([long_low, short_high], resources, [], headroom_mb=0)

    assert decisions[0][0].spec.name == "short-high"


def test_running_job_reserves_resources() -> None:
    resources = Resources(cpu_cores=4, gpus=(GpuSpec("0", 1000),))
    running = job("running", walltime=100, gpu_mem=600, cpu=2, gpu_count=1)
    running.state = "running"
    running.gpu_ids = ("0",)
    running.cpu_cores = (0, 1)
    queued = job("queued", walltime=10, gpu_mem=500, cpu=2, gpu_count=1)

    assert plan([queued], resources, [running], headroom_mb=0) == []


def test_multi_gpu_job_needs_two_devices() -> None:
    resources = Resources(
        cpu_cores=4,
        gpus=(GpuSpec("0", 1000), GpuSpec("1", 1000)),
    )
    multi = job("multi", walltime=10, gpu_mem=400, cpu=1, gpu_count=2)

    decisions = plan([multi], resources, [], headroom_mb=0)

    assert decisions[0][1].gpu_ids == ("0", "1")


def test_mig_instances_are_independent_devices() -> None:
    resources = Resources(
        cpu_cores=4,
        gpus=(
            GpuSpec("MIG-A", 500, mig=(MigSpec("MIG-A", 500),)),
            GpuSpec("MIG-B", 500, mig=(MigSpec("MIG-B", 500),)),
        ),
    )
    a = job("a", walltime=10, gpu_mem=400, gpu_count=1)
    b = job("b", walltime=5, gpu_mem=400, gpu_count=1)

    decisions = plan([a, b], resources, [], headroom_mb=0)

    assert {decisions[0][1].gpu_ids[0], decisions[1][1].gpu_ids[0]} == {"MIG-A", "MIG-B"}
