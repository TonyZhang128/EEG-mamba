#!/usr/bin/env python
"""Verify hashes and window alignment for one EXP-035 pilot Run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import zarr

from src.common.preprocess.splits import split_hash
from src.common.preprocess.store import _array_sha256, store_sha256

PROJECT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, help="e.g. /Users/zinnia/research/dataset/chbmit")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if args.run_id:
        run_path = PROJECT / "runs" / args.run_id
    else:
        run_path = sorted(p for p in (PROJECT / "runs").iterdir() if p.is_dir())[-1]
    summary = json.loads((run_path / "run.json").read_text(encoding="utf-8"))
    dataset = summary["dataset"]
    data_path = dataset_dir / "preprocessed" / run_path.name
    if not data_path.is_dir():
        data_path = run_path

    manifest_path = dataset_dir / "store" / summary["store_id"] / "store_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["store_sha256"] == store_sha256(manifest) == summary["store_sha256"]

    group = zarr.open_group(store=str(manifest_path.parent / "eeg.zarr"), mode="r")
    for rec_id, rec in manifest["recordings"].items():
        for seg_id, seg in rec["segments"].items():
            codes = group[f"{rec_id}/{seg_id}/data"][:]
            clipped = group[f"{rec_id}/{seg_id}/clipped"][:]
            assert codes.shape == clipped.shape
            assert clipped.dtype == "uint8"
            assert _array_sha256(codes) == seg["sha256"]
            assert _array_sha256(clipped) == seg["clipped_sha256"]
            assert int(clipped.sum()) == seg["n_clipped_samples"]

    split = json.loads((data_path / "splits" / "fold-0.json").read_text(encoding="utf-8"))
    assert split["sha256"] == split_hash(split) == summary["split_sha256"]
    assert not (set(split["train"]) & set(split["val"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["val"]) & set(split["test"]))

    index = pd.read_parquet(data_path / "index.parquet")
    window_ids = set(index["window_id"])
    for arm in ("A0", "A1", "A2", "A3"):
        masks = pd.read_parquet(data_path / "masks" / f"{arm}.parquet")
        assert len(masks) == len(index)
        assert set(masks["window_id"]) == window_ids
    feature_paths = sorted((data_path / "features").glob("*.parquet"))
    if "features" in summary:
        assert {path.stem for path in feature_paths} == set(summary["features"])
    for path in feature_paths:
        frame = pd.read_parquet(path)
        assert len(frame) == len(index), path
        assert set(frame["window_id"]) == window_ids, path

    print(
        f"{dataset} {summary['run_id']}: OK "
        f"(windows={len(index)}, features={len(feature_paths)})"
    )


if __name__ == "__main__":
    main()
