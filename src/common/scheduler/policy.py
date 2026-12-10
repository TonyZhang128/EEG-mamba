"""Makespan-oriented backfill and packing policy.

The policy is intentionally small and deterministic:

1. Longest-processing-time first, so long jobs are not delayed by a stream of
   short ones (the classical LPT makespan heuristic).
2. Shortest-job backfill into whatever capacity is left, so idle memory/cores
   are not wasted.

Actual durations are unknown; ``walltime_sec`` is the declared estimate.
Workload-characterization data should be used to set it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.common.scheduler.models import Job, Resources


@dataclass(frozen=True)
class Placement:
    gpu_ids: tuple[str, ...]
    cpu_cores: tuple[int, ...]


@dataclass
class _FreeState:
    resources: Resources
    free_mem: dict[str, int]
    jobs_on_gpu: Counter[str]
    free_cores: list[int]

    @classmethod
    def from_running(
        cls, resources: Resources, running: list[Job], headroom_mb: int
    ) -> _FreeState:
        free_mem = {
            gpu.id: max(0, gpu.memory_mb - headroom_mb) for gpu in resources.gpus
        }
        jobs_on_gpu: Counter[str] = Counter()
        used_cores: set[int] = set()
        for job in running:
            for gpu_id in job.gpu_ids:
                if gpu_id in free_mem:
                    free_mem[gpu_id] = max(0, free_mem[gpu_id] - job.spec.gpu_mem_mb)
                    jobs_on_gpu[gpu_id] += 1
            used_cores.update(core for core in job.cpu_cores if core < resources.cpu_cores)
        return cls(
            resources=resources,
            free_mem=free_mem,
            jobs_on_gpu=jobs_on_gpu,
            free_cores=[core for core in range(resources.cpu_cores) if core not in used_cores],
        )

    def try_place(self, job: Job) -> Placement | None:
        spec = job.spec
        if spec.cpu_threads > len(self.free_cores):
            return None
        cores = tuple(self.free_cores[: spec.cpu_threads])
        if spec.gpu_count == 0:
            return Placement(gpu_ids=(), cpu_cores=cores)

        candidates = [
            gpu
            for gpu in self.resources.gpus
            if self.jobs_on_gpu[gpu.id] < gpu.max_jobs
            and self.free_mem[gpu.id] >= spec.gpu_mem_mb
        ]
        if len(candidates) < spec.gpu_count:
            return None
        # Best-fit: leave the smallest usable remainder.
        candidates.sort(key=lambda gpu: (self.free_mem[gpu.id] - spec.gpu_mem_mb, gpu.id))
        chosen = candidates[: spec.gpu_count]
        return Placement(gpu_ids=tuple(gpu.id for gpu in chosen), cpu_cores=cores)

    def commit(self, job: Job, placement: Placement) -> None:
        for gpu_id in placement.gpu_ids:
            self.free_mem[gpu_id] -= job.spec.gpu_mem_mb
            self.jobs_on_gpu[gpu_id] += 1
        self.free_cores = [
            core for core in self.free_cores if core not in set(placement.cpu_cores)
        ]


def _lpt_key(job: Job) -> tuple:
    return (
        -job.spec.priority,
        -job.spec.walltime_sec,
        -job.spec.gpu_mem_mb,
        job.created_at,
    )


def _backfill_key(job: Job) -> tuple:
    return (
        -job.spec.priority,
        job.spec.walltime_sec,
        -job.spec.gpu_mem_mb,
        job.created_at,
    )


def plan(
    queued: list[Job],
    resources: Resources,
    running: list[Job],
    headroom_mb: int,
) -> list[tuple[Job, Placement]]:
    """Return the jobs to launch now, in launch order."""
    if not queued:
        return []
    state = _FreeState.from_running(resources, running, headroom_mb)
    decisions: list[tuple[Job, Placement]] = []
    remaining = list(queued)

    for job in sorted(remaining, key=_lpt_key):
        placement = state.try_place(job)
        if placement is None:
            continue
        decisions.append((job, placement))
        state.commit(job, placement)
        remaining.remove(job)

    for job in sorted(remaining, key=_backfill_key):
        placement = state.try_place(job)
        if placement is None:
            continue
        decisions.append((job, placement))
        state.commit(job, placement)

    return decisions
