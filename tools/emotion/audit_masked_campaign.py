"""Verify a running or completed campaign and independently recompute clustered summaries."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from src.common.utils.env import sha256
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.masked_margin_campaign import CONDITIONS, PROTOCOLS, SIZES

OUTPUT = Path("runs/exp-013-audits")


def audit(source, *, snapshot=False):
    if not snapshot:
        verify(source)
        if load(source / "status.json")["status"] != "completed":
            raise ValueError("Campaign did not complete")
    schedule = load(source / "schedule.json")
    journal = load(source / "batches.json")
    config = load(source / "config.json")
    tables = []
    for i, row in enumerate(journal):
        name = f"batch-{i:03d}.csv"
        if row["batch"] != name or sha256(source / name) != row["sha256"]:
            raise OSError(f"Missing or inconsistent digest for {name}")
        frame = pd.read_csv(source / name, keep_default_na=False)
        expected = {
            (sz, mode, label, rep)
            for sz in SIZES
            for mode in PROTOCOLS
            for label, _ in CONDITIONS
            for rep in range(config["replicas"])
        }
        keys = list(
            frame[["size", "mask", "condition", "replicate"]].itertuples(index=False, name=None)
        )
        if len(keys) != len(expected) or set(keys) != expected or not frame.batch.eq(i).all():
            raise ValueError(f"Incomplete or duplicate support rows in {name}")
        # When Δ=0 the calibrated p is mathematically the original p.
        # Preserve the exact identity in summaries of earlier threshold ties.
        same = frame.condition.isin(["null", "weak_signal"])
        frame.loc[same, "sensitivity_rejection_rate"] = frame.loc[same, "rejection_rate"]
        tables.append(frame)
    if not snapshot:
        finished = load(source / "completion.json")
        if (
            len(journal) != schedule["batches"]
            or finished["batches_completed"] != len(journal)
            or finished["elapsed_seconds"] < schedule["minimum_seconds"]
        ):
            raise ValueError("The batch count or minimum runtime gate failed")
    present = pd.concat(tables, ignore_index=True)
    columns = ("dimension", "log_support", "rejection_rate", "sensitivity_rejection_rate")
    summaries = []
    for (size, mask, condition), group in present.groupby(
        ["size", "mask", "condition"], sort=False
    ):
        stats = {
            "size": size,
            "mask": mask,
            "condition": condition,
            "supports": len(group),
            "observations": int(group.observations.iloc[0]),
        }
        if group.observations.nunique() != 1:
            raise ValueError("Observation budgets differ across random seeds")
        for c in columns:
            mean = group[c].mean()
            margin = (
                t.ppf(0.975, len(group) - 1) * group[c].std(ddof=1) / np.sqrt(len(group))
                if len(group) > 1
                else 0
            )
            lo, hi = mean - margin, mean + margin
            if c.endswith("rejection_rate"):
                lo, hi = max(0, lo), min(1, hi)
            stats.update({c: mean, f"{c}_lo95": lo, f"{c}_hi95": hi})
        summaries.append(stats)
    meta = {
        "batches_verified": len(journal),
        "scheduled_batches": schedule["batches"],
        "started_utc": schedule["started_utc"],
        "latest_batch_utc": journal[-1]["finished_utc"],
        "cpu_seconds": sum(r["cpu_seconds"] for r in journal),
        "snapshot": snapshot,
    }
    if not snapshot:
        meta.update(
            {
                "elapsed_seconds": finished["elapsed_seconds"],
                "wall_seconds": (
                    datetime.fromisoformat(finished["finished_utc"])
                    - datetime.fromisoformat(finished["started_utc"])
                ).total_seconds(),
                "recorded_summary_null_rows": int(
                    pd.read_csv(source / "summary.csv", keep_default_na=False)
                    .condition.eq("null")
                    .sum()
                ),
            }
        )
    return pd.DataFrame(summaries), meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    with recording(
        "campaign-audit",
        {"source": args.source.name, "snapshot": args.snapshot},
        output_root=OUTPUT,
    ) as out:
        result, meta = audit(args.source, snapshot=args.snapshot)
        dump(out / "verification.json", meta)
        result.to_csv(out / "summary.csv", index=False)
