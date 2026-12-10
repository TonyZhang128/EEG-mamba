#!/usr/bin/env python3
"""Check dataset-to-task links and reconcile the Benchmark table with the local catalog."""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

from src.common.preprocess.config import DATASET_CONFIGS

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "docs" / "01_benchmark"
DATASETS_DOC = "01_datasets.md"
CATALOG = ROOT.parent / "dataset" / "catalog.csv"
NUMERIC_FIELDS = ("n_units", "channels", "native_sfreq", "sfreq", "window_s", "step_s")


def parse_rows(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 10:
            raise ValueError(f"invalid dataset row: {line}")
        dataset_id, _, task, unit, channels, rates, windows, size, _, _ = cells
        task_link = re.fullmatch(r"\[[^]]+\]\((03_\d+_[a-z_]+\.md)\)", task)
        unit_count = re.fullmatch(r"(subject|patient) / (\d+)(?: Primary)?", unit)
        channel_count = re.match(r"\d+", channels)
        rate_pair = re.fullmatch(r"(\d+)→(\d+) Hz", rates)
        window_pair = re.fullmatch(r"(\d+(?:\.\d+)?) / (\d+(?:\.\d+)?)", windows)
        size_gb = re.fullmatch(r"\d+\.\d{2}", size)
        if not all((task_link, unit_count, channel_count, rate_pair, window_pair, size_gb)):
            raise ValueError(f"invalid task, units, signal values or size for {dataset_id}")
        rows.append(
            {
                "dataset_id": dataset_id.strip("`"),
                "task_doc": task_link[1],
                "unit": unit_count[1],
                "n_units": int(unit_count[2]),
                "channels": int(channel_count[0]),
                "native_sfreq": int(rate_pair[1]),
                "sfreq": int(rate_pair[2]),
                "window_s": float(window_pair[1]),
                "step_s": float(window_pair[2]),
                "size_gb": float(size_gb[0]),
            }
        )
    return rows


def load_catalog() -> dict[str, dict] | None:
    if not CATALOG.is_file():
        return None
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        return {row["dataset_id"]: row for row in csv.DictReader(handle)}


def main() -> int:
    try:
        rows = parse_rows((BENCHMARK / DATASETS_DOC).read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return 1

    errors = []
    seen = {row["dataset_id"] for row in rows}
    if len(rows) != len(seen):
        errors.append(f"{DATASETS_DOC} must contain unique dataset rows")
    if seen != set(DATASET_CONFIGS):
        errors.append(f"dataset ids differ: doc={sorted(seen)} configs={sorted(DATASET_CONFIGS)}")

    index = (BENCHMARK / "README.md").read_text(encoding="utf-8")
    for row in rows:
        dataset_id = row["dataset_id"]
        task_doc = row["task_doc"]
        if dataset_id in DATASET_CONFIGS:
            expected_task = Path(DATASET_CONFIGS[dataset_id]).parent.name
            task_name = Path(task_doc).stem.split("_", 2)[-1]
            if task_name != expected_task:
                errors.append(f"{dataset_id}: task doc={task_doc}, expected task={expected_task}")
        path = BENCHMARK / task_doc
        if f"]({task_doc})" not in index or not path.is_file():
            errors.append(f"{dataset_id}: {task_doc} is missing from the Benchmark index")
            continue
        task = path.read_text(encoding="utf-8").lower()
        if not re.search(rf"\b{re.escape(dataset_id)}\b", task):
            errors.append(f"{dataset_id}: missing from {task_doc}")

    catalog = load_catalog()
    if catalog is None:
        print(f"SKIP: {CATALOG} not found; external catalog reconciliation skipped")
    else:
        if seen != set(catalog):
            errors.append(f"dataset ids differ: doc={sorted(seen)} catalog={sorted(catalog)}")
        for row in rows:
            dataset_id = row["dataset_id"]
            if dataset_id not in catalog:
                continue
            source = catalog[dataset_id]
            for field in NUMERIC_FIELDS:
                try:
                    expected = float(source[field])
                except (KeyError, ValueError):
                    errors.append(f"{dataset_id}: catalog missing or invalid {field}")
                    continue
                if row[field] != expected:
                    errors.append(f"{dataset_id}.{field}: doc={row[field]} catalog={expected}")
            # The local catalog may label NMT by its 1:1 evaluation recording.
            expected_unit = source.get("unit")
            if dataset_id == "nmt" and expected_unit == "recording":
                expected_unit = "subject"
            if row["unit"] != expected_unit:
                errors.append(f"{dataset_id}.unit: doc={row['unit']} catalog={expected_unit}")

    if not all(protocol in index for protocol in ("BP-001", "BP-002")):
        errors.append("Benchmark index is missing the BP-001/BP-002 historical mapping")

    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print(f"OK: {len(rows)} dataset rows consistent with catalog and task documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
