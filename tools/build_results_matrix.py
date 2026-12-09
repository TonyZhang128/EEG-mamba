#!/usr/bin/env python3
"""Build docs/06_Results_Matrix.csv from existing run metrics.

The matrix currently records the classical baseline family:
  - DEAP: DE + LinearSVC, PSD + LinearSVC, DE-LDS + LibEER RBF-SVM
  - Six BP-002 tasks: B1 LinearSVC at A0 and A3, plus A3 - A0 paired delta

It reads existing artifacts; it does not train or re-evaluate anything.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "docs/06_Results_Matrix.csv"

FIELDS = [
    "dataset_id",
    "task",
    "protocol",
    "unit",
    "arm",
    "method_family",
    "method",
    "metric",
    "mean",
    "std",
    "ci_low",
    "ci_high",
    "n_units",
    "seed",
    "confirmatory",
    "source_run",
    "notes",
]


def f(x) -> str:
    if x is None or x == "":
        return ""
    return f"{float(x):.6f}"


def existing_deap_rows() -> list[dict]:
    if not OUT.exists():
        return []
    with OUT.open(encoding="utf-8") as fh:
        return [row for row in csv.DictReader(fh) if row["dataset_id"] == "deap"]


SIX_TASK = {
    "chbmit": {
        "path": PROJECT / "runs/20261208-chbmit-primary-cv/metrics.json",
        "task": "seizure vs non-seizure",
        "unit": "patient",
        "seed": "42 (5x5 CV)",
        "confirmatory": "true",
        "notes": "Primary 22 patients; 5-fold x 5-repeat grouped CV; subject macro-F1.",
    },
    "hmc": {
        "path": PROJECT / "runs/20261208-hmc-formal-b1/metrics.json",
        "task": "5-class sleep staging",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "23 test subjects; subject macro-F1; paired bootstrap by subject.",
    },
    "cucovid": {
        "path": PROJECT / "runs/20261208-cucovid-formal-b1/metrics.json",
        "task": "COVID vs control",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "false",
        "notes": "26 test subjects; subject-level; test seen before BP-002 freeze; exploratory.",
    },
    "bci2a": {
        "path": PROJECT / "runs/20261208-bci2a-formal-loso/metrics.json",
        "task": "4-class motor imagery",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "9-fold LOSO; subject macro-F1.",
    },
    "bci2b": {
        "path": PROJECT / "runs/20261208-bci2b-formal-loso/metrics.json",
        "task": "2-class motor imagery",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "9-fold LOSO; subject macro-F1.",
    },
    "nmt": {
        "path": PROJECT / "runs/20261208-nmt-formal-b1/metrics.json",
        "task": "normal vs abnormal",
        "unit": "recording",
        "seed": "42",
        "confirmatory": "false",
        "notes": "362 test recordings; recording-level; seed 42 only; seeds 43/44 pending.",
    },
}


def six_task_rows() -> list[dict]:
    rows = []
    for dataset_id, spec in SIX_TASK.items():
        d = json.loads(spec["path"].read_text())
        protocol = d.get("protocol", "")
        source = str(spec["path"].relative_to(PROJECT))

        if dataset_id in ("chbmit", "hmc"):
            res = d["results"]
            for arm in ("A0", "A3"):
                x = res[f"B1_{arm}"]
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "task": spec["task"],
                        "protocol": protocol,
                        "unit": spec["unit"],
                        "arm": arm,
                        "method_family": "classical",
                        "method": "B1 LinearSVC",
                        "metric": "macro_f1",
                        "mean": f(x["subject_macro_f1_mean"]),
                        "std": f(x["subject_macro_f1_std"]),
                        "ci_low": "",
                        "ci_high": "",
                        "n_units": x["n_subjects"],
                        "seed": spec["seed"],
                        "confirmatory": spec["confirmatory"],
                        "source_run": source,
                        "notes": spec["notes"],
                    }
                )
            delta = (
                res["B1_A3_minus_A0"]
                if "B1_A3_minus_A0" in res
                else d["paired_bootstrap_A3_minus_A0_subject_macro_f1"]
            )
        elif dataset_id in ("cucovid", "nmt"):
            res = d["results"]
            for arm in ("A0", "A3"):
                x = res[f"B1_{arm}"]
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "task": spec["task"],
                        "protocol": protocol,
                        "unit": spec["unit"],
                        "arm": arm,
                        "method_family": "classical",
                        "method": "B1 LinearSVC",
                        "metric": "macro_f1",
                        "mean": f(x["macro_f1"]),
                        "std": "",
                        "ci_low": "",
                        "ci_high": "",
                        "n_units": x["n"],
                        "seed": spec["seed"],
                        "confirmatory": spec["confirmatory"],
                        "source_run": source,
                        "notes": spec["notes"],
                    }
                )
            delta = res["B1_A3_minus_A0"]
        else:
            agg = d["aggregate"]
            for arm in ("A0", "A3"):
                x = agg[arm]
                rows.append(
                    {
                        "dataset_id": dataset_id,
                        "task": spec["task"],
                        "protocol": protocol,
                        "unit": spec["unit"],
                        "arm": arm,
                        "method_family": "classical",
                        "method": "B1 LinearSVC",
                        "metric": "macro_f1",
                        "mean": f(x["mean_macro_f1"]),
                        "std": f(x["std_macro_f1"]),
                        "ci_low": "",
                        "ci_high": "",
                        "n_units": x["n_subjects"],
                        "seed": spec["seed"],
                        "confirmatory": spec["confirmatory"],
                        "source_run": source,
                        "notes": spec["notes"],
                    }
                )
            delta = d["paired_bootstrap_A3_minus_A0_subject_macro_f1"]

        rows.append(
            {
                "dataset_id": dataset_id,
                "task": spec["task"],
                "protocol": protocol,
                "unit": spec["unit"],
                "arm": "A3-A0",
                "method_family": "classical",
                "method": "B1 LinearSVC",
                "metric": "macro_f1_delta",
                "mean": f(delta["mean"]),
                "std": "",
                "ci_low": f(delta["ci_low"]),
                "ci_high": f(delta["ci_high"]),
                "n_units": delta.get("n_subjects", delta.get("n", "")),
                "seed": spec["seed"],
                "confirmatory": spec["confirmatory"],
                "source_run": source,
                "notes": "Paired bootstrap 95% CI by independent unit.",
            }
        )
    return rows


def main() -> None:
    rows = existing_deap_rows() + six_task_rows()
    order = {k: i for i, k in enumerate(["deap", "chbmit", "hmc", "cucovid", "bci2a", "bci2b", "nmt"])}
    rows.sort(key=lambda r: (order[r["dataset_id"]], r["task"], r["arm"], r["method"]))
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
