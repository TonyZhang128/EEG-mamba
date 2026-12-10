#!/usr/bin/env python
"""Run the EXP-035 multi-dataset pilot on three train recordings per dataset."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.common.preprocess.config import load_config, preprocessed_dir, run_dir, write_json
from src.common.preprocess.pipeline import run_pilot
from src.common.preprocess.splits import load_split
from src.registry import get_adapter


def audit_chb_montage(cfg: dict) -> dict:
    import glob
    import os

    import mne

    mne.set_log_level("ERROR")
    normalized_channels = set(cfg["channels"])
    per_case = {}
    total_ok = 0
    total_files = 0
    for case_dir in sorted(glob.glob(str(Path(cfg["root"]) / "chb[0-9][0-9]"))):
        case = os.path.basename(case_dir)
        ok = 0
        bad = []
        for edf in sorted(glob.glob(os.path.join(case_dir, "*.edf"))):
            total_files += 1
            raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
            names = set()
            for name in raw.ch_names:
                if name.startswith(("--", ".")):
                    continue
                names.add(cfg.get("channel_aliases", {}).get(name, name))
            missing = normalized_channels - names
            if missing:
                bad.append({"file": os.path.basename(edf), "missing": sorted(missing), "n_channels": len(raw.ch_names)})
            else:
                ok += 1
                total_ok += 1
        per_case[case] = {"ok": ok, "total": ok + len(bad), "bad": bad}
    return {
        "dataset": "chbmit",
        "common_channels": cfg["channels"],
        "n_files": total_files,
        "n_ok": total_ok,
        "n_bad": total_files - total_ok,
        "per_case": per_case,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", nargs="+", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force-store", action="store_true")
    parser.add_argument("--force-run", action="store_true")
    parser.add_argument("--skip-moabb", action="store_true")
    args = parser.parse_args()

    outputs = []
    for config_path in args.config:
        cfg = load_config(config_path)
        if cfg.get("blocked"):
            print(json.dumps({"dataset": cfg["name"], "status": "blocked", "reason": cfg.get("blocker_reason")}, ensure_ascii=False))
            outputs.append({"dataset": cfg["name"], "status": "blocked"})
            continue

        run_id = args.run_id or (
            datetime.now().strftime("%Y%m%d-%H%M%S") + f"_multidataset-pilot_{cfg['name']}_fold0"
        )
        if len(args.config) > 1 and args.run_id:
            run_id = f"{args.run_id}_{cfg['name']}"
        print(f"[{cfg['name']}] run_id={run_id}", flush=True)
        summary = run_pilot(cfg, run_id, force_store=args.force_store, force_run=args.force_run)
        run_path = run_dir(cfg, run_id)

        if cfg["name"] == "chbmit":
            audit = audit_chb_montage(cfg)
            audit.update(summary.get("inventory_audit", {}))
            write_json(run_path / "metadata" / "chb_montage_audit.json", audit)
            print(f"[chbmit] montage audit: {audit['n_ok']}/{audit['n_files']} EDFs usable", flush=True)

        if cfg["name"] in ("bci2a", "bci2b") and not args.skip_moabb:
            from src.tasks.motor_imagery.loaders.bci import verify_with_moabb

            subjects = sorted({rec.unit_id for rec in _pilot_records(cfg, run_path)})
            moabb = verify_with_moabb(cfg, subjects)
            write_json(run_path / "metadata" / "moabb_check.json", moabb)
            print(f"[{cfg['name']}] MOABB check: {moabb['subjects']}", flush=True)

        (run_path / "logs" / "pilot.log").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
        )
        outputs.append(summary)
        print(
            f"[{cfg['name']}] windows={summary['windows']['total']} "
            f"elapsed={summary['timings_s']['total']}s peak={summary['peak_memory_mb']}MB",
            flush=True,
        )

    print(json.dumps(outputs, indent=2, ensure_ascii=False))


def _pilot_records(cfg: dict, run_path: Path):
    load_split(preprocessed_dir(cfg, run_path.name) / "splits" / "fold-0.json")
    adapter = get_adapter(cfg["name"])
    inventory = adapter.inventory(cfg)
    chosen = set(json.loads((run_path / "run.json").read_text(encoding="utf-8"))["pilot_recordings"])
    return [rec for rec in inventory.recordings if rec.recording_id in chosen]


if __name__ == "__main__":
    main()
