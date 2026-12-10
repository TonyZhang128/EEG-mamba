"""Time-bounded Monte Carlo calibration with separately checkpointed independent batches."""

from argparse import ArgumentParser
from datetime import datetime, timedelta, timezone
from itertools import product
from pathlib import Path
from time import monotonic, sleep, thread_time

import numpy as np
import pandas as pd
from scipy.special import expit

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber
from src.tasks.emotion.evaluation.margin_sensitivity import sensitivity_p, support_dimension
from tools.emotion.deap_diagnostic_run import dump, recording

OUTPUT = Path("runs/exp-013")
SEED = 20261215
SIZES = (6, 8)
PROTOCOLS = ("complete", "balanced_75", "random_75", "concentrated_75")
CONDITIONS = (
    ("null", 0),
    ("weak_signal", 0.25),
    ("aligned_nuisance_1", 1),
    ("aligned_nuisance_2", 2),
    ("aligned_nuisance_3", 3),
)
ALPHA = 0.05


def prepare_mask(n, mode, rng):
    full = np.ones((n, n), dtype=bool)
    if mode == "complete":
        return full
    degree = round(0.75 * n)
    if mode == "balanced_75":
        offsets = rng.choice(n, degree, replace=False)
        pattern = np.isin((np.arange(n)[:, None] + np.arange(n)) % n, offsets)
        return pattern[rng.permutation(n)][:, rng.permutation(n)]
    if mode == "random_75":
        full.flat[rng.choice(n * n, n * (n - degree), replace=False)] = False
        return full
    if mode == "concentrated_75":
        full[:, rng.choice(n, n - degree, replace=False)] = False
        return full
    raise ValueError(f"Unknown mask design {mode}")


def one_geometry(n, scenario, rng, m, draws):
    mask = prepare_mask(n, scenario, rng)
    nuisance = rng.normal(size=(n, 1)) + rng.normal(size=(1, n))
    y = (rng.random((n, n)) < expit(nuisance)).astype(int)
    fiber = MarginFiber(y, mask)
    trial_score = np.where(mask, rng.normal(size=(n, n)), 0)
    variable = fiber.variable_cells()
    dimension = support_dimension(variable)
    lo, hi = fiber.score_range(trial_score)
    osc = hi - lo
    null = np.einsum("dij,ij->d", fiber.sample(m, rng), trial_score)
    eps = 32 * np.finfo(float).eps * np.abs(trial_score).sum()
    rows = []
    for kind, amount in CONDITIONS:
        used_osc = 0.0
        if kind.startswith("aligned"):
            tilt = 0.0 if osc == 0 else amount / osc
            used_osc = amount
        else:
            tilt = amount
        sample = fiber.sample(draws, rng, scores=tilt * trial_score)
        observed = np.einsum("dij,ij->d", sample, trial_score)
        p = (1 + (null[:, None] >= observed - eps).sum(axis=0)) / (1 + m)
        rows.append(
            {
                "size": n,
                "mask": scenario,
                "condition": kind,
                "observations": int(mask.sum()),
                "log_support": fiber.log_size,
                "dimension": dimension,
                "rejection_rate": float((p <= ALPHA).mean()),
                "sensitivity_rejection_rate": float((sensitivity_p(p, used_osc) <= ALPHA).mean()),
            }
        )
    return rows


def publish_batch(data, out, i):
    name = f"batch-{i:03d}.csv"
    temp = out / (name + ".tmp")
    data.to_csv(temp, index=False)
    temp.replace(out / name)
    return {"batch": name, "sha256": sha256(out / name)}


def run_campaign(out, args):
    start = monotonic()
    utc = datetime.now(timezone.utc)
    elapsed_required = 3600 * args.hours
    deadline = utc + timedelta(seconds=elapsed_required)
    dump(
        out / "schedule.json",
        {
            "started_utc": utc.isoformat(),
            "deadline_utc": deadline.isoformat(),
            "minimum_seconds": elapsed_required,
            "batches": args.batches,
        },
    )
    journals = []
    child_seeds = np.random.SeedSequence(SEED).spawn(args.batches)
    for i, seed in enumerate(child_seeds):
        due = start + elapsed_required * i / (args.batches - 1)
        while (remaining := due - monotonic()) > 0:
            sleep(min(30, remaining))
        cpu_started = thread_time()
        moment = datetime.now(timezone.utc)
        rng = np.random.default_rng(seed)
        records = []
        for n, protocol in product(SIZES, PROTOCOLS):
            for replica in range(args.replicas):
                for row in one_geometry(n, protocol, rng, args.null_draws, args.outcome_draws):
                    records.append({"batch": i, "replicate": replica, **row})
        if args.hours and thread_time() - cpu_started > 300:
            raise RuntimeError("A campaign batch exceeded its single-thread CPU budget")
        log_entry = {
            **publish_batch(pd.DataFrame(records), out, i),
            "started_utc": moment.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "cpu_seconds": thread_time() - cpu_started,
        }
        journals.append(log_entry)
        journal = out / "batches.json"
        temp = journal.with_suffix(".tmp")
        dump(temp, journals)
        temp.replace(journal)
        print(f"Batch {i + 1}/{args.batches} completed.")
    if any(sha256(out / line["batch"]) != line["sha256"] for line in journals):
        raise OSError("Campaign batch digest mismatch")
    frame = pd.concat(
        [pd.read_csv(out / line["batch"], keep_default_na=False) for line in journals],
        ignore_index=True,
    )
    summary = (
        frame.groupby(["size", "mask", "condition"], sort=False)
        .agg(
            supports=("dimension", "size"),
            mean_dimension=("dimension", "mean"),
            zero_dimension_rate=("dimension", lambda x: (x == 0).mean()),
            mean_log_support=("log_support", "mean"),
            rejection_rate=("rejection_rate", "mean"),
            sensitivity_rejection_rate=("sensitivity_rejection_rate", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    dump(
        out / "completion.json",
        {
            "started_utc": utc.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": monotonic() - start,
            "batches_completed": len(journals),
            "cpu_seconds": sum(row["cpu_seconds"] for row in journals),
        },
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=5)
    parser.add_argument("--batches", type=int, default=21)
    parser.add_argument("--replicas", type=int, default=12)
    parser.add_argument("--null-draws", type=int, default=999)
    parser.add_argument("--outcome-draws", type=int, default=16)
    args = parser.parse_args()
    if not (0 <= args.hours <= 12 and 2 <= args.batches <= 60 and 1 <= args.replicas <= 64):
        parser.error("Unsupported campaign hours, batch count, or support count")
    if not (19 <= args.null_draws <= 2999 and 1 <= args.outcome_draws <= 64):
        parser.error("Unsupported Monte Carlo draw count")
    with recording(
        "masked-margin-campaign",
        {**vars(args), "seed": SEED, "alpha": ALPHA},
        output_root=OUTPUT,
    ) as out:
        run_campaign(out, args)


if __name__ == "__main__":
    main()
