from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from src.preprocess.store import build_or_open_store, open_store, read_segment, store_sha256
from src.preprocess.types import RecordingInfo, SegmentData


def _cfg(tmp: str) -> dict:
    return {
        "name": "toy",
        "output_root": tmp,
        "store_id": "pilot-v1",
        "sfreq": 128,
        "_config_sha256": "config-hash",
    }


def _rec() -> RecordingInfo:
    return RecordingInfo("rec1", "sub1", Path("/tmp/toy.edf"), meta={})


def _load(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    rng = np.random.default_rng(0)
    data = rng.normal(scale=10.0, size=(2, 1024)).astype(np.float32)
    return [SegmentData("0", data, 256.0, ("a", "b"), {"kind": "toy"})]


def test_a0_store_roundtrip_and_reuse() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(tmp)
        manifest = build_or_open_store(cfg, [_rec()], _load)
        assert manifest["store_sha256"] == store_sha256(manifest)
        assert manifest["recordings"]["rec1"]["segments"]["0"]["n_samples"] == 512
        assert manifest["recordings"]["rec1"]["segments"]["0"]["max_quant_error_uv"] < 0.01

        group = open_store(cfg)
        decoded = read_segment(group, "rec1", "0")
        assert decoded.shape == (2, 512)
        assert decoded.dtype == np.float32

        reused = build_or_open_store(cfg, [_rec()], _load)
        assert reused["store_sha256"] == manifest["store_sha256"]

        rebuilt = build_or_open_store(cfg, [_rec()], _load, force=True)
        assert rebuilt["store_sha256"] == manifest["store_sha256"]
