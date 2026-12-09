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

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path("/Users/zinnia/research/dataset")
OUT = PROJECT / "docs/06_Results_Matrix.csv"
DEAP_BASELINE = PROJECT / "runs/exp-002/20261201-163037_statistics_83a465fe/baseline.csv"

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


def deap_rows() -> list[dict]:
    df = pd.read_csv(DEAP_BASELINE)
    models = {
        "de_svm": "DE + LinearSVC",
        "psd_svm": "PSD + LinearSVC",
        "libeer_svm_de_lds": "DE-LDS + LibEER RBF-SVM",
    }
    rows = []
    for _, r in df[df["model"].isin(models)].iterrows():
        protocol = str(r["protocol"])
        n_units = 32 if protocol == "subject-dependent" else 6
        rows.append(
            {
                "dataset_id": "deap",
                "task": str(r["task"]),
                "protocol": f"BP-001 v2.0 {protocol}",
                "unit": "subject",
                "arm": "LibEER",
                "method_family": "classical",
                "method": models[r["model"]],
                "metric": "macro_f1",
                "mean": f(r["subject_f1"]),
                "std": f(r["seed_sd"]),
                "ci_low": f(r["lo"]),
                "ci_high": f(r["hi"]),
                "n_units": n_units,
                "seed": "42-46",
                "confirmatory": "true",
                "source_run": str(DEAP_BASELINE.relative_to(PROJECT)),
                "notes": "Subject-weighted trial Macro-F1; 5 seeds; 95% percentile bootstrap by subject."
                + (" 6 test subjects per seed." if protocol == "subject-independent" else ""),
            }
        )
    return rows


SIX_TASK = {
    "chbmit": {
        "path": DATASET_ROOT / "chbmit/runs/20261208-chbmit-primary-cv/metrics.json",
        "task": "seizure vs non-seizure",
        "unit": "patient",
        "seed": "42 (5x5 CV)",
        "confirmatory": "true",
        "notes": "Primary 22 patients; 5-fold x 5-repeat grouped CV; subject macro-F1.",
    },
    "hmc": {
        "path": DATASET_ROOT / "hmc/runs/20261208-hmc-formal-b1/metrics.json",
        "task": "5-class sleep staging",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "23 test subjects; subject macro-F1; paired bootstrap by subject.",
    },
    "cucovid": {
        "path": DATASET_ROOT / "cucovid/runs/20261208-cucovid-formal-b1/metrics.json",
        "task": "COVID vs control",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "false",
        "notes": "26 test subjects; subject-level; test seen before BP-002 freeze; exploratory.",
    },
    "bci2a": {
        "path": DATASET_ROOT / "bci2a/runs/20261208-bci2a-formal-loso/metrics.json",
        "task": "4-class motor imagery",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "9-fold LOSO; subject macro-F1.",
    },
    "bci2b": {
        "path": DATASET_ROOT / "bci2b/runs/20261208-bci2b-formal-loso/metrics.json",
        "task": "2-class motor imagery",
        "unit": "subject",
        "seed": "42",
        "confirmatory": "true",
        "notes": "9-fold LOSO; subject macro-F1.",
    },
    "nmt": {
        "path": DATASET_ROOT / "nmt/runs/20261208-nmt-formal-b1/metrics.json",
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
        source = str(spec["path"].relative_to(DATASET_ROOT))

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
    rows = deap_rows() + six_task_rows()
    order = {k: i for i, k in enumerate(["deap", "chbmit", "hmc", "cucovid", "bci2a", "bci2b", "nmt"])}
    rows.sort(key=lambda r: (order[r["dataset_id"]], r["task"], r["arm"], r["method"]))
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
