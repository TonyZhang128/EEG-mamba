#!/usr/bin/env python
"""Build full A0 store, windows, masks and B1/B1a/B3 features for one dataset."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import pandas as pd

from src.common.preprocess.config import (
    full_preprocess_dir,
    load_config,
    run_dir,
    with_overrides,
    write_json,
)
from src.common.preprocess.pipeline import (
    _class_coverage,
    _mask_summary,
    _start_peak_monitor,
    _write_frames,
    _write_source_snapshot,
    extract_features,
    windows_for_recordings,
)
from src.common.preprocess.splits import build_split, split_hash, write_split
from src.common.preprocess.store import build_or_open_store
from src.registry import get_adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--store-id", default="full-v1")
    parser.add_argument("--force-store", action="store_true")
    parser.add_argument("--exclude-units", default=None, help="comma-separated unit IDs to exclude")
    args = parser.parse_args()

    cfg = with_overrides(load_config(args.config), store_id=args.store_id)
    name = cfg["name"]
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{name}-full-preprocess"
    run_path = run_dir(cfg, run_id)
    data_path = full_preprocess_dir(cfg, run_id)
    if data_path != run_path and (data_path.exists() or run_path.exists()):
        raise FileExistsError(f"{run_id} already exists; use a new Run ID")
    for sub in ("splits", "masks", "features", "metadata"):
        (data_path / sub).mkdir(parents=True, exist_ok=True)
    (run_path / "logs").mkdir(parents=True, exist_ok=True)
    write_json(run_path / "effective_config.json", cfg)
    stop, peak = _start_peak_monitor()
    adapter = get_adapter(name)

    t0 = time.perf_counter()
    inventory = adapter.inventory(cfg)
    split = build_split(cfg, inventory)
    write_split(data_path / "splits" / "fold-0.json", split)
    write_json(
        data_path / "metadata" / "inventory.json",
        {
            "dataset": inventory.dataset,
            "units": [{"unit_id": u.unit_id, "labels": u.labels, "n_recordings": u.n_recordings} for u in inventory.units],
            "n_recordings": len(inventory.recordings),
            "exclusions": inventory.exclusions,
            "audit": inventory.audit,
        },
    )
    exclude_units = set(args.exclude_units.split(",")) if args.exclude_units else set()
    recordings = [rec for rec in inventory.recordings if rec.unit_id not in exclude_units]
    print(f"[{name}] inventory {len(inventory.recordings)} recordings; selected {len(recordings)}; building store {cfg['store_id']}", flush=True)

    t_store = time.perf_counter()
    manifest = build_or_open_store(cfg, recordings, adapter.load_recording, force=args.force_store)
    store_s = time.perf_counter() - t_store

    t_windows = time.perf_counter()
    windows = windows_for_recordings(cfg, adapter, manifest, recordings)
    index = pd.DataFrame([w.as_row() for w in windows])
    index.to_parquet(data_path / "index.parquet", compression="zstd", index=False)
    windows_s = time.perf_counter() - t_windows

    t_features = time.perf_counter()
    extraction = extract_features(cfg, manifest, recordings, windows)
    features_s = time.perf_counter() - t_features

    acc = extraction["accumulators"]
    mask_frames = [frame for arm in ("A0", "A1", "A2", "A3") for frame in acc["masks"][arm]]
    masks = pd.concat(mask_frames, ignore_index=True).sort_values(["arm", "window_id"]).reset_index(drop=True)
    masks.to_parquet(data_path / "masks" / "all_arms.parquet", compression="zstd", index=False)
    for arm in ("A0", "A1", "A2", "A3"):
        masks[masks["arm"] == arm].to_parquet(data_path / "masks" / f"{arm}.parquet", compression="zstd", index=False)

    feature_rows = {}
    for arm in ("A0", "A1", "A2", "A3"):
        for kind in ("B1", "B1a", "B3"):
            if not acc[arm][kind]:
                continue
            feature_rows[f"{kind}_{arm}"] = _write_frames(
                acc[arm][kind], data_path / "features" / f"{kind}_{arm}.parquet"
            )

    stop.set()
    summary = {
        "dataset": name,
        "run_id": run_id,
        "status": "ok",
        "store_id": cfg["store_id"],
        "store_sha256": manifest["store_sha256"],
        "split_sha256": split_hash(split),
        "n_units": len(inventory.units),
        "n_recordings": len(recordings),
        "windows": {
            "total": int(len(windows)),
            "by_label": {str(k): int(v) for k, v in index["label_name"].value_counts().items()},
            "by_split_unit": {
                s: int(index["subject_id"].isin(split[s]).sum()) for s in ("train", "val", "test")
            },
        },
        "masks": _mask_summary(masks),
        "class_coverage_by_split": _class_coverage(inventory, split),
        "inventory_audit": inventory.audit,
        "features": feature_rows,
        "timings_s": {
            "store": round(store_s, 3),
            "windows": round(windows_s, 3),
            "features": round(features_s, 3),
            "total": round(time.perf_counter() - t0, 3),
        },
        "peak_memory_mb": round(peak[0] / (1024.0 * 1024.0), 1),
    }
    if data_path != run_path:
        write_json(data_path / "effective_config.json", cfg)
    summary["source_snapshot"] = _write_source_snapshot(run_path)
    write_json(run_path / "run.json", summary)
    (run_path / "logs" / "pilot.log").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
