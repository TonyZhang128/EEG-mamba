#!/usr/bin/env python3
"""Cross-check the docs/01 dataset table against the generated catalog.

The authoritative per-dataset records live outside the repository
(/Users/zinnia/research/dataset). When that volume is absent (CI), only
internal consistency is checked and the external comparison is skipped.

Run via `scripts/check.sh` or directly:
    uv run --locked python -m tools.check_benchmark_doc
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "01_Benchmark_Protocol.md"
CATALOG = Path("/Users/zinnia/research/dataset/catalog.csv")

N_COLUMNS = 10
NUMERIC_FIELDS = (
    ("n_units", "n_units"),
    ("channels", "channels"),
    ("native_sfreq", "native_sfreq"),
    ("sfreq", "sfreq"),
    ("window_s", "window_s"),
    ("step_s", "step_s"),
)


def parse_rows(text: str) -> list[dict]:
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("### 1.1"))
    except StopIteration:
        raise SystemExit("FAIL: docs/01 has no '### 1.1' section") from None

    rows = []
    for line in lines[start + 1 :]:
        if line.startswith("## "):
            break
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != N_COLUMNS:
            continue
        if cells[0].startswith("dataset_id") or all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        if not cells[0].startswith("`"):
            continue
        rows.append(parse_row(cells))
    return rows


def parse_row(cells: list[str]) -> dict:
    unit_n = re.search(r"/\s*(\d+)", cells[3])
    channels = re.search(r"(\d+)", cells[4])
    sfreq = re.search(r"(\d+)\s*→\s*(\d+)", cells[5])
    window = re.search(r"([\d.]+)\s*/\s*([\d.]+)", cells[6])
    section = re.search(r"§(\d+)", cells[2])
    return {
        "dataset_id": cells[0].strip("` "),
        "name": cells[1],
        "task": cells[2],
        "section": int(section.group(1)) if section else None,
        "n_units": int(unit_n.group(1)) if unit_n else None,
        "channels": int(channels.group(1)) if channels else None,
        "native_sfreq": int(sfreq.group(1)) if sfreq else None,
        "sfreq": int(sfreq.group(2)) if sfreq else None,
        "window_s": float(window.group(1)) if window else None,
        "step_s": float(window.group(2)) if window else None,
        "store": cells[8].strip("` "),
        "status": cells[9],
    }


def load_catalog() -> dict[str, dict] | None:
    if not CATALOG.exists():
        return None
    with CATALOG.open(newline="", encoding="utf-8") as handle:
        return {row["dataset_id"]: row for row in csv.DictReader(handle)}


def section_bodies(text: str) -> dict[int, str]:
    bodies: dict[int, str] = {}
    current: int | None = None
    chunks: dict[int, list[str]] = {}
    for line in text.splitlines():
        match = re.match(r"^## (\d+)\.", line)
        if match:
            current = int(match.group(1))
            chunks[current] = []
            continue
        if current is not None:
            chunks[current].append(line)
    for number, lines in chunks.items():
        bodies[number] = "\n".join(lines)
    return bodies


def main() -> int:
    text = DOC.read_text(encoding="utf-8")
    rows = parse_rows(text)
    errors: list[str] = []

    if len(rows) != 7:
        errors.append(f"§1.1 has {len(rows)} dataset rows, expected 7")
    seen = [row["dataset_id"] for row in rows]
    if len(seen) != len(set(seen)):
        errors.append("§1.1 contains duplicate dataset_id rows")

    bodies = section_bodies(text)
    for row in rows:
        if row["section"] is None or row["section"] not in bodies:
            errors.append(f"{row['dataset_id']}: task column has no valid §N")
        elif row["dataset_id"] not in bodies[row["section"]]:
            errors.append(
                f"{row['dataset_id']}: not described under §{row['section']} "
                f"({row['task']})"
            )

    catalog = load_catalog()
    if catalog is None:
        print(f"SKIP: {CATALOG} not found; external catalog reconciliation skipped")
    else:
        if set(seen) != set(catalog):
            errors.append(
                "dataset ids differ: doc="
                f"{sorted(seen)} catalog={sorted(catalog)}"
            )
        for row in rows:
            source = catalog.get(row["dataset_id"])
            if source is None:
                continue
            for doc_field, catalog_field in NUMERIC_FIELDS:
                try:
                    expected = float(source[catalog_field])
                except (KeyError, ValueError):
                    errors.append(f"{row['dataset_id']}: catalog missing {catalog_field}")
                    continue
                actual = row[doc_field]
                if actual is None or float(actual) != expected:
                    errors.append(
                        f"{row['dataset_id']}.{doc_field}: doc={actual} "
                        f"catalog={source[catalog_field]}"
                    )
            expected_store = "processed/deap" if row["dataset_id"] == "deap" else source.get("store_id")
            if row["store"] != expected_store:
                errors.append(
                    f"{row['dataset_id']}.store: doc={row['store']} catalog={expected_store}"
                )

    if "BP-001" not in bodies.get(7, "") or "BP-002" not in bodies.get(7, ""):
        errors.append("§7.8 does not document the historical BP-001/BP-002 mapping")

    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print(f"OK: {len(rows)} dataset rows consistent with catalog and task sections")
    return 0


if __name__ == "__main__":
    sys.exit(main())
