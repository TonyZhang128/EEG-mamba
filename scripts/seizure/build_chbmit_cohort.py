#!/usr/bin/env python
"""Build the BP-002 v1.2 CHB primary/exploratory cohort manifest."""

from __future__ import annotations

import json

import pandas as pd

from src.common.preprocess.config import load_config, preprocessed_dir, run_dir, write_json
from src.registry import get_adapter


def main() -> None:
    cfg = load_config("configs/seizure/chbmit.yaml")
    run_id = "20261208-chbmit-cohort-v12"
    run_path = run_dir(cfg, run_id)
    data_path = preprocessed_dir(cfg, run_id)
    coverage = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
    inventory = get_adapter("chbmit").inventory(cfg)
    seizures = {unit.unit_id: unit.labels.get("seizures", 0) for unit in inventory.units}
    windows = pd.read_parquet(data_path / "metadata" / "chbmit_seizure_windows.parquet")

    primary = []
    exploratory = []
    for row in coverage["by_patient"]:
        subject_windows = windows[windows["subject_id"] == row["subject_id"]]
        record = {
            "patient": row["subject_id"],
            "candidate_seizure_windows": int(row["seizure_candidate"]),
            "valid_seizure_windows": int(row["seizure_valid"]),
            "retention": round(float(row["seizure_retention"]), 6),
            "independent_seizure_events": int(seizures.get(row["subject_id"], 0)),
            "avg_valid_channels": round(float(subject_windows["valid_channels"].mean()), 6),
            "included": bool(row["pass"]),
        }
        (primary if row["pass"] else exploratory).append(record)

    exploratory_windows = windows[windows["subject_id"] == "chb09"].copy()
    exploratory_path = data_path / "metadata" / "chb09_exploratory_windows.parquet"
    exploratory_windows.to_parquet(exploratory_path, compression="zstd", index=False)

    manifest = {
        "protocol": "BP-002 v1.2",
        "policy": "channel_level >=9/18 valid channels; no threshold change",
        "primary_cohort": {
            "n_patients": len(primary),
            "patients": primary,
        },
        "exploratory_cohort": {
            "n_patients": len(exploratory),
            "patients": exploratory,
            "windows_file": str(exploratory_path),
            "note": "chb09 valid windows retained; excluded from primary training/evaluation",
        },
        "excluded_recordings": coverage.get("excluded_recordings", []),
        "coverage_run": coverage["run_id"],
    }
    write_json(data_path / "metadata" / "chbmit_cohort.json", manifest)
    (data_path / "metadata" / "primary_patients.txt").write_text(
        "\n".join(row["patient"] for row in primary) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "primary": len(primary),
        "exploratory": len(exploratory),
        "exploratory_windows": len(exploratory_windows),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
