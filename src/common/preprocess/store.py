"""A0 shared waveform store: 128 Hz, int16, ~10 s chunks, zstd.

Layout (inside ``<store_id>/eeg.zarr``)::

    <recording_id>/<segment_id>/data   int16 (n_channels, n_samples)

Quantisation is per channel and per segment: ``x = code * scale + offset`` with
``scale`` in microvolts per code.  The store is immutable for a given
``store_id``; a Run references it through the manifest SHA-256.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import zarr
from numcodecs import Zstd

from .config import canonical_json, read_json, sha256_text, store_path, write_json
from .types import RecordingInfo, SegmentData

SCHEMA = "eeg-mamba-a0/2"
CHUNK_SAMPLES = 1280  # 10 s at 128 Hz
COMPRESSOR_LEVEL = 3


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resample_segment(seg: SegmentData, target_sfreq: int) -> np.ndarray:
    """Resample (C, N) microvolt data to ``target_sfreq`` with anti-aliasing."""
    import mne

    if abs(seg.sfreq - target_sfreq) < 1e-9:
        return np.ascontiguousarray(seg.data, dtype=np.float32)
    up, down = _ratio(int(round(seg.sfreq)), int(target_sfreq))
    out = mne.filter.resample(
        np.asarray(seg.data, dtype=np.float64),
        up=up,
        down=down,
        axis=-1,
        method="polyphase",
        npad="auto",
        verbose=False,
    )
    return np.ascontiguousarray(out, dtype=np.float32)


def _ratio(sfreq: int, target: int) -> tuple[int, int]:
    g = np.gcd(sfreq, target)
    return target // g, sfreq // g


def resample_clipped(mask: np.ndarray | None, native_sfreq: float, target_sfreq: int, n_target: int) -> np.ndarray:
    """Max-pool a native-rate clipping mask onto the target sample grid."""
    if mask is None:
        return np.zeros((1, n_target), dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] == 0:
        return np.zeros((0, n_target), dtype=bool)
    if abs(native_sfreq - target_sfreq) < 1e-9:
        return np.ascontiguousarray(mask[:, :n_target])
    bounds = (np.arange(n_target, dtype=np.int64) * float(native_sfreq) / float(target_sfreq)).astype(int)
    bounds = np.clip(bounds, 0, mask.shape[1] - 1)
    if np.any(np.diff(bounds) <= 0):  # upsampling or irregular grid: nearest sample
        return np.ascontiguousarray(mask[:, np.rint(np.arange(n_target) * native_sfreq / target_sfreq).astype(int)])
    return np.maximum.reduceat(mask.astype(np.uint8), bounds, axis=-1).astype(bool)


def encode_int16(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Per-channel min/max int16 encoding.  x: (C, N) float microvolts."""
    x = np.asarray(x, dtype=np.float64)
    xmin = x.min(axis=1)
    xmax = x.max(axis=1)
    scale = (xmax - xmin) / 65535.0
    scale = np.where(scale > 0, scale, 1.0)
    offset = xmin + 32768.0 * scale
    codes = np.rint((x - offset[:, None]) / scale[:, None])
    codes = np.clip(codes, -32768, 32767).astype(np.int16)
    decoded = codes.astype(np.float64) * scale[:, None] + offset[:, None]
    max_err = float(np.max(np.abs(decoded - x))) if x.size else 0.0
    return np.ascontiguousarray(codes), scale, offset, max_err


def decode_int16(codes: np.ndarray, scale, offset) -> np.ndarray:
    x = np.asarray(codes, dtype=np.float32) * np.asarray(scale, dtype=np.float32)[:, None]
    x += np.asarray(offset, dtype=np.float32)[:, None]
    return x


def _array_sha256(codes: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(codes).tobytes()).hexdigest()


def store_sha256(manifest: dict) -> str:
    # created_utc is build metadata; the hash must describe store content so a
    # force rebuild is byte-identical for verification.
    volatile = {"store_sha256", "created_utc"}
    body = {k: v for k, v in manifest.items() if k not in volatile}
    return sha256_text(canonical_json(body))


def build_or_open_store(
    cfg: dict,
    recordings: list[RecordingInfo],
    load_recording,
    *,
    force: bool = False,
) -> dict:
    """Build the A0 store for ``recordings`` or reuse a verified one.

    ``load_recording(cfg, rec) -> list[SegmentData]`` returns native-rate,
    channel-selected microvolt segments.
    """
    root = store_path(cfg)
    manifest_path = root.parent / "store_manifest.json"
    expected = {rec.recording_id for rec in recordings}

    if manifest_path.exists() and not force:
        manifest = read_json(manifest_path)
        if (
            manifest.get("store_sha256") == store_sha256(manifest)
            and manifest.get("config_sha256") == cfg["_config_sha256"]
            and set(manifest.get("recordings", {})) == expected
        ):
            _verify_manifest(root, manifest)
            return manifest
        raise RuntimeError(
            f"{manifest_path} exists but does not match the current config/recordings; "
            "rerun with --force-store to rebuild"
        )

    root.parent.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(store=zarr.DirectoryStore(str(root)), mode="w")
    group.attrs.update({"schema": SCHEMA, "dataset": cfg["name"], "sfreq": int(cfg["sfreq"])})

    manifest = {
        "schema": SCHEMA,
        "dataset": cfg["name"],
        "store_id": cfg["store_id"],
        "sfreq": int(cfg["sfreq"]),
        "dtype": "int16",
        "chunk_samples": CHUNK_SAMPLES,
        "compressor": f"zstd-{COMPRESSOR_LEVEL}",
        "config_sha256": cfg["_config_sha256"],
        "created_utc": _utc_now(),
        "recordings": {},
    }

    for rec in recordings:
        segments = load_recording(cfg, rec)
        if not segments:
            raise RuntimeError(f"{rec.recording_id}: adapter returned no segments")
        rec_group = group.create_group(rec.recording_id)
        rec_manifest = {
            "unit_id": rec.unit_id,
            "session": rec.session,
            "source_path": str(rec.path),
            "segments": {},
        }
        for seg in segments:
            target = resample_segment(seg, int(cfg["sfreq"]))
            clipped = resample_clipped(seg.clipped, seg.sfreq, int(cfg["sfreq"]), target.shape[1])
            if clipped.shape[0] == 1 and seg.clipped is None:
                clipped = np.zeros_like(target, dtype=bool)
            codes, scale, offset, max_err = encode_int16(target)
            seg_group = rec_group.require_group(seg.segment_id)
            ds = seg_group.create_dataset(
                "data",
                data=codes,
                chunks=(codes.shape[0], CHUNK_SAMPLES),
                compressor=Zstd(level=COMPRESSOR_LEVEL),
                dtype="int16",
                overwrite=True,
            )
            ds.attrs.update(
                {
                    "scale": scale.tolist(),
                    "offset": offset.tolist(),
                    "channels": list(seg.channel_names),
                    "sfreq": int(cfg["sfreq"]),
                }
            )
            seg_group.create_dataset(
                "clipped",
                data=clipped.astype(np.uint8),
                chunks=(codes.shape[0], CHUNK_SAMPLES),
                compressor=Zstd(level=COMPRESSOR_LEVEL),
                dtype="uint8",
                overwrite=True,
            )
            rec_manifest["segments"][seg.segment_id] = {
                "n_samples": int(codes.shape[1]),
                "channels": list(seg.channel_names),
                "scale": scale.tolist(),
                "offset": offset.tolist(),
                "sha256": _array_sha256(codes),
                "clipped_sha256": _array_sha256(clipped.astype(np.uint8)),
                "n_clipped_samples": int(clipped.sum()),
                "max_quant_error_uv": max_err,
                "meta": _jsonable(seg.meta),
            }
        manifest["recordings"][rec.recording_id] = rec_manifest

    manifest["store_sha256"] = store_sha256(manifest)
    write_json(manifest_path, manifest)
    _verify_manifest(root, manifest)
    return manifest


def _verify_manifest(root: Path, manifest: dict) -> None:
    group = zarr.open_group(store=zarr.DirectoryStore(str(root)), mode="r")
    for rec_id, rec in manifest["recordings"].items():
        for seg_id, seg in rec["segments"].items():
            codes = group[f"{rec_id}/{seg_id}/data"][:]
            if codes.shape != (len(seg["channels"]), seg["n_samples"]):
                raise RuntimeError(f"{rec_id}/{seg_id}: stored shape {codes.shape} does not match manifest")
            if codes.dtype != np.int16:
                raise RuntimeError(f"{rec_id}/{seg_id}: stored dtype {codes.dtype} is not int16")
            if _array_sha256(codes) != seg["sha256"]:
                raise RuntimeError(f"{rec_id}/{seg_id}: SHA-256 mismatch after store round-trip")
            clipped = group[f"{rec_id}/{seg_id}/clipped"][:]
            if clipped.shape != codes.shape or clipped.dtype != np.uint8:
                raise RuntimeError(f"{rec_id}/{seg_id}: clipped mask shape/dtype mismatch")
            if _array_sha256(clipped) != seg["clipped_sha256"]:
                raise RuntimeError(f"{rec_id}/{seg_id}: clipped mask SHA-256 mismatch")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def open_store(cfg: dict):
    return zarr.open_group(store=zarr.DirectoryStore(str(store_path(cfg))), mode="r")


def read_segment(group, recording_id: str, segment_id: str) -> np.ndarray:
    """Return decoded (C, N) float32 microvolts."""
    ds = group[f"{recording_id}/{segment_id}/data"]
    return decode_int16(ds[:], ds.attrs["scale"], ds.attrs["offset"])


def read_clipped(group, recording_id: str, segment_id: str) -> np.ndarray:
    """Return the (C, N) bool ADC-rail mask at the target rate."""
    return group[f"{recording_id}/{segment_id}/clipped"][:].astype(bool)
