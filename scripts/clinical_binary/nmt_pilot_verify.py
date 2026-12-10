#!/usr/bin/env python
"""Verify an NMT pilot Run: labels, subject isolation and window products.

Checks that pilot recordings are drawn only from the train split, that every
window label equals the audited recording-level label in Labels.csv, that the
subject split is disjoint, and that every arm/feature table shares the
candidate window set.

Usage:
    PYTHONPATH=. uv run --locked --group multidataset \
      python -m scripts.clinical_binary.nmt_pilot_verify \
        --config configs/clinical_binary/nmt.yaml \
        --run-dir /Users/zinnia/research/EEG-mamba/runs/<run_id> \
        --out docs/03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_pilot_verify.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.common.preprocess.config import load_config, preprocessed_dir
from src.tasks.clinical_binary.loaders.nmt import load_label_rows


def verify(cfg: dict, run_dir: Path) -> dict:
    summary = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    data_path = preprocessed_dir(cfg, run_dir.name)
    split = json.loads((data_path / "splits" / "fold-0.json").read_text(encoding="utf-8"))
    inventory = json.loads((run_dir / "metadata" / "inventory.json").read_text(encoding="utf-8"))
    manifest_path = run_dir.parent.parent / "store" / summary["store_id"] / "store_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = pd.read_parquet(data_path / "index.parquet")
    labels = load_label_rows(cfg)
    units = {row["unit_id"]: row["labels"] for row in inventory["units"]}
    original = {
        rec_id: rec["segments"]["0"]["meta"]["original_filename"]
        for rec_id, rec in manifest["recordings"].items()
    }

    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    pilot = set(summary["pilot_recordings"])

    label_mismatches = []
    for row in index.itertuples(index=False):
        original_name = original.get(row.subject_id)
        source = labels.get(original_name or "")
        if source is None or source["label"] != row.label_name:
            label_mismatches.append(
                {
                    "window_id": row.window_id,
                    "subject_id": row.subject_id,
                    "expected": None if source is None else source["label"],
                    "actual": row.label_name,
                }
            )
    expected_index = {name: int(code) for code, name in cfg["labels"].items()}
    label_index_mismatches = [
        row.window_id
        for row in index.itertuples(index=False)
        if int(row.label) != expected_index.get(row.label_name, -1)
    ]

    window_ids = set(index["window_id"])
    product_mismatches = {}
    for arm in ("A0", "A1", "A2", "A3"):
        frame = pd.read_parquet(data_path / "masks" / f"{arm}.parquet")
        if set(frame["window_id"]) != window_ids or len(frame) != len(index):
            product_mismatches[f"masks/{arm}"] = {"rows": len(frame), "shared_windows": False}
    for path in sorted((data_path / "features").glob("*.parquet")):
        frame = pd.read_parquet(path)
        if set(frame["window_id"]) != window_ids or len(frame) != len(index):
            product_mismatches[f"features/{path.name}"] = {"rows": len(frame), "shared_windows": False}

    pilot_labels = {
        rec: {"windows": int(len(group)), "labels": sorted(group.unique().tolist())}
        for rec, group in index.groupby("recording_id")["label_name"]
    }

    checks = {
        "split_disjoint": not (train & val or train & test or val & test),
        "pilot_recordings_in_train": pilot <= train,
        "pilot_each_subject_one_recording": len(pilot) == len(set(index["subject_id"])),
        "index_recording_is_subject": bool((index["recording_id"] == index["subject_id"]).all()),
        "index_labels_match_labels_csv": not label_mismatches,
        "index_label_codes_consistent": not label_index_mismatches,
        "both_classes_in_pilot": len(set(index["label_name"])) == 2,
        "all_pilot_recordings_have_windows": all(row["windows"] > 0 for row in pilot_labels.values()),
        "arms_and_features_share_window_set": not product_mismatches,
    }
    return {
        "run_id": summary["run_id"],
        "passed": all(checks.values()),
        "checks": checks,
        "n_units_inventory": len(units),
        "split_units": {"train": len(train), "val": len(val), "test": len(test)},
        "pilot_recordings": sorted(pilot),
        "pilot_labels": dict(sorted(pilot_labels.items())),
        "n_windows": int(len(index)),
        "label_mismatches": label_mismatches[:20],
        "label_index_mismatches": label_index_mismatches[:20],
        "product_mismatches": product_mismatches,
        "inventory_audit": summary.get("inventory_audit", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify NMT pilot labels, isolation and window products")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = verify(load_config(args.config), args.run_dir)
    text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    print(("PASS" if report["passed"] else "FAIL") + f": {report['run_id']}")
    for name, ok in report["checks"].items():
        print(f"  {'ok' if ok else 'FAIL'}  {name}")


if __name__ == "__main__":
    main()
