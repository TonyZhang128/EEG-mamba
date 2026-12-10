"""Pilot orchestration: freeze split, build A0 store, index windows, extract B1/B1a/B3."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.registry import get_adapter

from ..features.bandpower import bandpower, flatten_features, hjorth
from ..features.riemannian import covariance_names, covariance_vectors
from .arms import build_a1, zscore_windows
from .config import preprocessed_dir, run_dir, write_json
from .masks import all_valid_frame, mask_frame, recording_artifact_stats, window_reasons
from .splits import assert_disjoint, build_split, load_split, split_hash, write_split
from .store import build_or_open_store, open_store, read_clipped, read_segment
from .types import Inventory, RecordingInfo, Window

ARMS = ("A0", "A1", "A2", "A3")


def select_pilot_recordings(cfg: dict, inventory: Inventory, split: dict, adapter) -> list[RecordingInfo]:
    n = int(cfg.get("pilot", {}).get("n_recordings", 3))
    train = set(split["train"])
    unit_labels = {u.unit_id: u.labels for u in inventory.units}
    by_unit: dict[str, list[RecordingInfo]] = {}
    for rec in sorted(inventory.recordings, key=lambda r: (r.unit_id, r.recording_id)):
        if rec.unit_id in train:
            by_unit.setdefault(rec.unit_id, []).append(rec)

    stratum_key = cfg.get("split", {}).get("stratify_by")
    groups: dict[str, list[str]] = {}
    for unit_id in sorted(by_unit):
        key = str(unit_labels[unit_id].get(stratum_key, "all")) if stratum_key else "all"
        groups.setdefault(key, []).append(unit_id)

    # Round-robin across strata so the three pilot units cover the label space.
    queues = [groups[key] for key in sorted(groups)]
    unit_order: list[str] = []
    while any(queues) and len(unit_order) < n:
        for queue in queues:
            if queue and len(unit_order) < n:
                unit_order.append(queue.pop(0))

    def ordered(recs: list[RecordingInfo]) -> list[RecordingInfo]:
        if cfg.get("pilot", {}).get("prefer_seizure") and cfg["name"] == "chbmit":
            return sorted(recs, key=lambda r: (len(r.meta.get("seizures", [])) == 0, r.recording_id))
        return recs

    chosen: list[RecordingInfo] = []
    for unit_id in unit_order:
        for rec in ordered(by_unit[unit_id]):
            reason = adapter.check_recording(cfg, rec)
            if reason is None:
                chosen.append(rec)
                break
    if len(chosen) < n:
        raise RuntimeError(f"{cfg['name']}: only {len(chosen)} loadable train recordings, expected {n}")
    return chosen


def windows_for_recordings(cfg: dict, adapter, manifest: dict, recordings: list[RecordingInfo]) -> list[Window]:
    windows: list[Window] = []
    for rec in recordings:
        segments = [
            {"segment_id": seg_id, "n_samples": seg["n_samples"], "meta": seg["meta"]}
            for seg_id, seg in manifest["recordings"][rec.recording_id]["segments"].items()
        ]
        windows.extend(adapter.build_windows(cfg, rec, segments))
    return sorted(windows, key=lambda w: (w.recording_id, w.segment_id, w.start))


def _stack(x: np.ndarray, windows: list[Window]) -> np.ndarray:
    return np.stack([x[:, w.start : w.end] for w in windows], axis=0)


def _lengths(windows: list[Window]) -> set[int]:
    return {w.end - w.start for w in windows}


def _empty_accumulators(cfg: dict) -> dict:
    acc = {arm: {"B1": [], "B1a": [], "B3": []} for arm in ARMS}
    acc["masks"] = {arm: [] for arm in ARMS}
    return acc


def extract_features(
    cfg: dict,
    manifest: dict,
    recordings: list[RecordingInfo],
    windows: list[Window],
    *,
    batch_size: int = 256,
) -> dict:
    sfreq = int(cfg["sfreq"])
    bands = {name: tuple(v) for name, v in cfg["features"]["bands"].items()}
    feature_cfg = cfg["features"]
    use_amp_mad = bool(cfg.get("artifacts", {}).get("use_amp_mad", True))
    channel_level = cfg.get("artifacts", {}).get("clipping_policy") == "channel_level"
    min_valid_channels = int(cfg.get("artifacts", {}).get("min_valid_channels", 1))
    b3 = bool(feature_cfg.get("b3", False))
    group = open_store(cfg)
    acc = _empty_accumulators(cfg)
    timings: dict[str, float] = {}

    for rec in recordings:
        t_rec = time.perf_counter()
        rec_windows = [w for w in windows if w.recording_id == rec.recording_id]
        segments = manifest["recordings"][rec.recording_id]["segments"]
        loaded = {}
        for seg_id in segments:
            x0 = read_segment(group, rec.recording_id, seg_id)
            clipped = read_clipped(group, rec.recording_id, seg_id)
            a1 = build_a1(x0, sfreq, float(cfg["notch_hz"]))
            loaded[seg_id] = (clipped, x0, a1)

        concatenated_a1 = np.concatenate([loaded[s][2] for s in segments], axis=1)
        stats = recording_artifact_stats(concatenated_a1)
        channel_names = list(cfg["channels"])

        for seg_id, (clipped, x0, a1) in loaded.items():
            seg_windows = [w for w in rec_windows if w.segment_id == seg_id]
            if not seg_windows:
                continue
            by_len: dict[int, list[Window]] = {}
            for win in seg_windows:
                by_len.setdefault(win.end - win.start, []).append(win)
            for wins in by_len.values():
                for start in range(0, len(wins), batch_size):
                    batch = wins[start : start + batch_size]
                    clipped_b = _stack(clipped, batch)
                    x0_b = _stack(x0, batch)
                    a1_b = _stack(a1, batch)
                    a3_b = zscore_windows(a1_b, eps=float(feature_cfg["zscore_eps"]))

                    reasons = window_reasons(
                        a1_b,
                        clipped_b,
                        stats,
                        use_amp_mad=use_amp_mad,
                        channel_level=channel_level,
                        min_valid_channels=min_valid_channels,
                        channel_names=channel_names,
                    )
                    invalid_ch = (
                        clipped_b.any(axis=-1)
                        | (a1_b.std(axis=-1) < 1.0)
                        | ~np.isfinite(a1_b).all(axis=-1)
                    )
                    acc["masks"]["A2"].append(mask_frame(batch, reasons, "A2"))
                    acc["masks"]["A3"].append(mask_frame(batch, reasons, "A3"))

                    for arm, xb in (("A0", x0_b), ("A1", a1_b), ("A2", a1_b), ("A3", a3_b)):
                        bp, band_names = bandpower(
                            xb,
                            sfreq,
                            bands,
                            nperseg=int(feature_cfg["welch_nperseg"]),
                            log_floor=float(feature_cfg["log_floor"]),
                        )
                        if arm == "A3":
                            hj, hj_names = hjorth(xb, eps=float(feature_cfg["hjorth_eps"]))
                            hj_values, hj_used = hj, hj_names[1:]
                            hj = hj_values[:, :, 1:]
                        else:
                            hj, hj_names = hjorth(xb, eps=float(feature_cfg["hjorth_eps"]))
                            hj_used = hj_names

                        b1_values, b1_names = flatten_features(
                            bp, hj, channel_names, band_names, hj_used
                        )
                        if channel_level:
                            b1_values = _mask_channel_features(
                                b1_values, b1_names, invalid_ch, channel_names
                            )
                        acc[arm]["B1"].append(_frame(batch, b1_values, b1_names))
                        b1a_values, b1a_names = flatten_features(
                            bp, None, channel_names, band_names
                        )
                        if channel_level:
                            b1a_values = _mask_channel_features(
                                b1a_values, b1a_names, invalid_ch, channel_names
                            )
                        acc[arm]["B1a"].append(_frame(batch, b1a_values, b1a_names))
                        if b3:
                            if channel_level:
                                raise NotImplementedError("B3 covariance is not defined with channel-level masking")
                            cov = covariance_vectors(xb)
                            acc[arm]["B3"].append(_frame(batch, cov, covariance_names(channel_names)))
        timings[rec.recording_id] = round(time.perf_counter() - t_rec, 3)

    n_channels = len(cfg["channels"])
    acc["masks"]["A0"] = [
        all_valid_frame([w for w in windows if w.recording_id == r.recording_id], "A0", n_channels)
        for r in recordings
    ]
    acc["masks"]["A1"] = [
        all_valid_frame([w for w in windows if w.recording_id == r.recording_id], "A1", n_channels)
        for r in recordings
    ]
    return {"accumulators": acc, "timings": timings}


def _mask_channel_features(
    values: np.ndarray,
    names: list[str],
    invalid_ch: np.ndarray,
    channels: list[str],
) -> np.ndarray:
    if not invalid_ch.any():
        return values
    index = {channel: idx for idx, channel in enumerate(channels)}
    out = np.array(values, dtype=np.float64, copy=True)
    for column, name in enumerate(names):
        channel = name.split("__", 1)[1]
        out[invalid_ch[:, index[channel]], column] = np.nan
    return out.astype(values.dtype)


def _frame(windows: list[Window], values: np.ndarray, names: list[str]) -> pd.DataFrame:
    meta = pd.DataFrame([w.as_row() for w in windows])
    features = pd.DataFrame(values, columns=names)
    return pd.concat([meta.reset_index(drop=True), features], axis=1)


def _write_frames(frames: list[pd.DataFrame], path: Path, sort_key: str = "window_id") -> int:
    if not frames:
        return 0
    df = pd.concat(frames, ignore_index=True).sort_values(sort_key).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    return len(df)


def _start_peak_monitor(interval_s: float = 0.05):
    import threading

    import psutil

    process = psutil.Process()
    peak = [process.memory_info().rss]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(interval_s):
            peak[0] = max(peak[0], process.memory_info().rss)

    threading.Thread(target=sample, daemon=True).start()
    return stop, peak


def _blockers(cfg: dict, masks: pd.DataFrame, split: dict, inventory: Inventory) -> list[dict]:
    a2 = masks[masks["arm"] == "A2"]
    if a2.empty:
        return [{"gate": "A2", "reason": "no A2 mask rows"}]
    out = []
    overall = float(a2["valid"].mean())
    if cfg["name"] == "chbmit":
        seizure = a2[a2["label_name"] == "seizure"]
        retention = float(seizure["valid"].mean()) if len(seizure) else 0.0
        if retention < 0.8:
            out.append(
                {
                    "gate": "A2",
                    "reason": f"seizure-window retention {retention:.3f} < 0.80; all remaining rejections are verifiable EDF clipping in chb03/chb07",
                }
            )
    elif cfg["name"] == "hmc":
        per_subject = a2.groupby("subject_id")["valid"].mean()
        weak = per_subject[per_subject < 0.2]
        if len(weak):
            out.append(
                {
                    "gate": "A2",
                    "reason": f"clipping leaves <20% windows for {sorted(weak.index.tolist())}; review channel/recording exclusion",
                }
            )
    elif cfg["name"] == "cucovid":
        groups = inventory.audit.get("groups", {})
        for group, row in groups.items():
            if row.get("subjects_after", 0) < 20:
                out.append(
                    {
                        "gate": "CUCOVID coverage",
                        "reason": f"{group}: only {row.get('subjects_after', 0)} subjects remain after photic exclusion",
                    }
                )
    elif cfg["name"].startswith("bci") and overall < 0.8:
        out.append({"gate": "A2", "reason": f"overall A2 retention {overall:.3f} < 0.80 by clipping/flat/nonfinite"})
    elif cfg["name"] == "nmt":
        units = {unit.unit_id: unit for unit in inventory.units}
        for split_name in ("train", "val", "test"):
            counts: dict[str, int] = {}
            for unit_id in split[split_name]:
                label = units[unit_id].labels["label"]
                counts[label] = counts.get(label, 0) + 1
            if len(counts) < 2:
                out.append(
                    {
                        "gate": "G1",
                        "reason": f"{split_name} split lacks a class: {counts}",
                    }
                )
    return out


def _nmt_g1_status(cfg: dict, inventory: Inventory) -> str:
    audit = inventory.audit
    counts = audit.get("label_counts", {})
    expected = set(cfg["labels"].values())
    n_matched = audit.get("n_matched", 0)
    n_labels = audit.get("n_label_rows", 0)
    unmatched = audit.get("unmatched_labels", [])
    if set(counts) != expected or n_matched != n_labels or unmatched:
        return (
            f"G1 failed: matched {n_matched}/{n_labels}, labels {counts}, "
            f"unmatched {len(unmatched)}"
        )
    return (
        f"G1 passed: {n_matched}/{n_labels} recordnames matched, "
        f"labels {dict(sorted(counts.items()))}"
    )


def _valid_counts(masks: pd.DataFrame) -> dict:
    out: dict = {}
    for (arm, label_name), group in masks.groupby(["arm", "label_name"]):
        out.setdefault(str(arm), {})[str(label_name)] = {
            "valid": int(group["valid"].sum()),
            "total": len(group),
            "retention": round(float(group["valid"].sum()) / len(group), 4),
        }
    return out


def _mask_summary(masks: pd.DataFrame) -> dict:
    out: dict = {}
    for arm in ARMS:
        sub = masks[masks["arm"] == arm]
        if sub.empty:
            continue
        reasons = {
            key: int(sub[key].sum())
            for key in ("flat", "nonfinite", "clipped", "high_amplitude", "amp_mad")
        }
        by_label = {}
        for label_name, group in sub.groupby("label_name"):
            by_label[str(label_name)] = {
                "valid": int(group["valid"].sum()),
                "total": len(group),
                "retention": round(float(group["valid"].sum()) / len(group), 4),
            }
        out[arm] = {
            "valid": int(sub["valid"].sum()),
            "total": len(sub),
            "retention": round(float(sub["valid"].sum()) / len(sub), 4),
            "reasons": reasons,
            "by_label": by_label,
        }
    return out


def _class_coverage(inventory: Inventory, split: dict) -> dict:
    units = {unit.unit_id: unit for unit in inventory.units}
    out: dict = {}
    for split_name in ("train", "val", "test"):
        epoch_counts: dict[str, int] = {}
        dominant_counts: dict[str, int] = {}
        unit_label_counts: dict[str, int] = {}
        for unit_id in split[split_name]:
            labels = units[unit_id].labels
            for key, value in labels.items():
                if key.startswith("stage_") and isinstance(value, (int, float)):
                    epoch_counts[key[len("stage_") :]] = epoch_counts.get(
                        key[len("stage_") :], 0
                    ) + int(value)
            dominant = labels.get("dominant_stage")
            if dominant is not None:
                dominant_counts[str(dominant)] = dominant_counts.get(str(dominant), 0) + 1
            unit_label = labels.get("label")
            if unit_label is not None:
                unit_label_counts[str(unit_label)] = unit_label_counts.get(str(unit_label), 0) + 1
        out[split_name] = {
            "epochs_by_class": dict(sorted(epoch_counts.items())),
            "dominant_subjects": dict(sorted(dominant_counts.items())),
            "unit_labels": dict(sorted(unit_label_counts.items())),
        }
    return out


def run_pilot(cfg: dict, run_id: str, *, force_store: bool = False, force_run: bool = False) -> dict:
    if cfg.get("blocked"):
        raise RuntimeError(f"{cfg['name']} is blocked: {cfg.get('blocker_reason')}")
    started = time.perf_counter()
    stop_monitor, peak_rss = _start_peak_monitor()
    adapter = get_adapter(cfg["name"])
    run_path = run_dir(cfg, run_id)
    data_path = preprocessed_dir(cfg, run_id)
    if (run_path.exists() or data_path.exists()) and not force_run:
        raise FileExistsError(f"{run_path} exists; pass --force-run or use a new Run ID")
    run_path.mkdir(parents=True, exist_ok=True)
    (run_path / "logs").mkdir(exist_ok=True)
    for sub in ("splits", "masks", "features", "metadata"):
        (data_path / sub).mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    inventory = adapter.inventory(cfg)
    inventory_s = time.perf_counter() - t

    t = time.perf_counter()
    split = build_split(cfg, inventory)
    split_path = data_path / "splits" / "fold-0.json"
    if split_path.exists():
        try:
            existing = load_split(split_path)
        except RuntimeError:
            existing = None
        if existing and (
            existing["dataset"] == split["dataset"]
            and existing["seed"] == split["seed"]
            and existing["train"] == split["train"]
            and existing["val"] == split["val"]
            and existing["test"] == split["test"]
        ):
            split = existing
    assert_disjoint(split)
    write_split(split_path, split)
    split_s = time.perf_counter() - t
    write_json(data_path / "metadata" / "inventory.json", {
        "dataset": inventory.dataset,
        "units": [{"unit_id": u.unit_id, "labels": u.labels, "n_recordings": u.n_recordings} for u in inventory.units],
        "n_recordings": len(inventory.recordings),
        "exclusions": inventory.exclusions,
    })

    t = time.perf_counter()
    recordings = select_pilot_recordings(cfg, inventory, split, adapter)
    manifest = build_or_open_store(cfg, recordings, adapter.load_recording, force=force_store)
    store_s = time.perf_counter() - t

    t = time.perf_counter()
    windows = windows_for_recordings(cfg, adapter, manifest, recordings)
    index = pd.DataFrame([w.as_row() for w in windows])
    index.to_parquet(data_path / "index.parquet", compression="zstd", index=False)
    windows_s = time.perf_counter() - t

    t = time.perf_counter()
    extraction = extract_features(cfg, manifest, recordings, windows)
    features_s = time.perf_counter() - t

    acc = extraction["accumulators"]
    mask_frames = []
    for arm in ARMS:
        mask_frames.extend(acc["masks"][arm])
    masks = pd.concat(mask_frames, ignore_index=True).sort_values(["arm", "window_id"]).reset_index(drop=True)
    masks.to_parquet(data_path / "masks" / "all_arms.parquet", compression="zstd", index=False)
    for arm in ARMS:
        masks[masks["arm"] == arm].to_parquet(
            data_path / "masks" / f"{arm}.parquet", compression="zstd", index=False
        )

    feature_rows = {}
    for arm in ARMS:
        for kind in ("B1", "B1a", "B3"):
            if not acc[arm][kind]:
                continue
            path = data_path / "features" / f"{kind}_{arm}.parquet"
            feature_rows[f"{kind}_{arm}"] = _write_frames(acc[arm][kind], path)

    window_ids = {arm: set(masks.loc[masks["arm"] == arm, "window_id"]) for arm in ARMS}
    if any(window_ids[arm] != window_ids["A0"] for arm in ARMS):
        raise RuntimeError("arms do not share the same candidate window set")

    elapsed = round(time.perf_counter() - started, 3)
    stop_monitor.set()
    peak_mb = round(peak_rss[0] / (1024.0 * 1024.0), 1)
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    leakage = {
        "split_disjoint": not (train & val or train & test or val & test),
        "split_units": {"train": len(train), "val": len(val), "test": len(test)},
        "arms_share_candidate_windows": all(window_ids[arm] == window_ids["A0"] for arm in ARMS),
        "fitted_steps": [
            "A2 thresholds estimated per recording without labels",
            "A3 z-score per window without cross-sample fitting",
            "B3 tangent reference deferred to fold-local training",
        ],
        "scaler_fit_scope": "not fitted in pilot; src.common.baselines.linear_svc fits on train rows only",
    }
    if not leakage["split_disjoint"] or not leakage["arms_share_candidate_windows"]:
        raise RuntimeError(f"{cfg['name']}: leakage audit failed: {leakage}")
    summary = {
        "dataset": cfg["name"],
        "run_id": run_id,
        "status": "ok",
        "provenance": _provenance(),
        "store_id": cfg["store_id"],
        "store_sha256": manifest["store_sha256"],
        "config_sha256": cfg["_config_sha256"],
        "config_path": cfg["_config_path"],
        "split_path": str(split_path),
        "split_sha256": split_hash(split),
        "leakage_audit": leakage,
        "pilot_recordings": [rec.recording_id for rec in recordings],
        "n_units_inventory": len(inventory.units),
        "n_units_split": {key: len(split[key]) for key in ("train", "val", "test")},
        "inventory_exclusions": inventory.exclusions,
        "windows": {
            "total": len(windows),
            "by_recording": {rec.recording_id: int((index["recording_id"] == rec.recording_id).sum()) for rec in recordings},
            "by_label": {str(k): int(v) for k, v in index["label_name"].value_counts().items()},
            "by_unit": {str(k): int(v) for k, v in index["subject_id"].value_counts().items()},
        },
        "masks": _mask_summary(masks),
        "mask_retention_by_label": _valid_counts(masks),
        "class_coverage_by_split": _class_coverage(inventory, split),
        "inventory_audit": inventory.audit,
        "blockers": _blockers(cfg, masks, split, inventory),
        "features": feature_rows,
        "timings_s": {
            "inventory": round(inventory_s, 3),
            "split": round(split_s, 3),
            "store": round(store_s, 3),
            "windows": round(windows_s, 3),
            "features": round(features_s, 3),
            "per_recording_features": extraction["timings"],
            "total": elapsed,
        },
        "peak_memory_mb": peak_mb,
        "gates": {
            "G0": "dependencies and disk checked before pilot",
            "G1": _nmt_g1_status(cfg, inventory) if cfg["name"] == "nmt" else "not applicable",
            "G2": "see metadata/chb_montage_audit.json" if cfg["name"] == "chbmit" else "not applicable",
            "G3": "B2/ICA not run in this pilot",
            "G4": "feature extraction <= 1 h" if features_s <= 3600 else "feature extraction exceeded 1 h",
            "G5": "leakage audit in tests/unit/test_multidataset_*.py",
            "G6": "RQ/Benchmark protocol not yet registered; pilot only",
        },
    }
    summary["source_snapshot"] = _write_source_snapshot(run_path)
    write_json(run_path / "run.json", summary)
    write_json(run_path / "effective_config.json", cfg)
    write_json(data_path / "effective_config.json", cfg)
    (run_path / "dataset_card.md").write_text(_dataset_card(summary), encoding="utf-8")
    return summary


def _write_source_snapshot(run_path: Path) -> dict:
    import hashlib
    import tarfile

    root = Path(__file__).resolve().parents[3]
    patterns = [
        "src/common/**/*.py",
        "src/tasks/**/*.py",
        "src/registry.py",
        "configs/*/*.yaml",
        "scripts/cross_task/multidataset_pilot.py",
        "scripts/cross_task/check_multidataset_artifacts.py",
        "scripts/sleep/hmc_sn032_sensitivity.py",
        "scripts/clinical_binary/cucovid_llamando_sensitivity.py",
        "scripts/cross_task/full_coverage_check.py",
        "scripts/cross_task/multidataset_full_preprocess.py",
        "scripts/cross_task/multidataset_formal_train.py",
        "scripts/seizure/build_chbmit_cohort.py",
        "scripts/seizure/chbmit_cv_train.py",
        "scripts/clinical_binary/nmt_g1_audit.py",
        "scripts/clinical_binary/nmt_pilot_verify.py",
        "tests/cross_task/test_multidataset_*.py",
        "pyproject.toml",
        "uv.lock",
    ]
    files = sorted({path for pattern in patterns for path in root.glob(pattern)})
    target = run_path / "metadata" / "source.tar.gz"
    with tarfile.open(target, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(root)))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {"path": str(target), "sha256": digest, "files": len(files)}


def _provenance() -> dict:
    import platform
    import subprocess

    import mne
    import moabb
    import pyarrow
    import sklearn
    import zarr

    def run(*cmd: str) -> str | None:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:  # noqa: BLE001
            return None

    return {
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(run("git", "status", "--porcelain")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mne": mne.__version__,
        "moabb": moabb.__version__,
        "scikit_learn": sklearn.__version__,
        "pyarrow": pyarrow.__version__,
        "zarr": zarr.__version__,
    }


def _dataset_card(summary: dict) -> str:
    lines = [
        f"# Pilot card: {summary['dataset']}",
        "",
        f"- Run ID: `{summary['run_id']}`",
        f"- Store: `{summary['store_id']}` (`{summary['store_sha256']}`)",
        f"- Split: `{summary['split_path']}` (`{summary['split_sha256']}`)",
        f"- Pilot recordings: {', '.join(summary['pilot_recordings'])}",
        f"- Candidate windows: {summary['windows']['total']}",
        f"- Elapsed: {summary['timings_s']['total']} s; peak RSS: {summary['peak_memory_mb']} MB",
        "",
        "## Windows by label",
        "",
        *[f"- {key}: {value}" for key, value in summary["windows"]["by_label"].items()],
        "",
        "## Mask retention",
        "",
        "| Arm | Valid | Total | Retention |",
        "| --- | --- | --- | --- |",
    ]
    for arm, stats in summary["masks"].items():
        lines.append(f"| {arm} | {stats['valid']} | {stats['total']} | {stats['retention']} |")
    lines += [
        "",
        "## A2 flags (hard: flat/nonfinite/clipped; quality: high_amplitude/amp_mad)",
        "",
        "| Arm | flat | nonfinite | clipped | high_amplitude | amp_mad |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for arm, stats in summary["masks"].items():
        flags = stats["reasons"]
        lines.append(
            f"| {arm} | {flags['flat']} | {flags['nonfinite']} | {flags['clipped']} | "
            f"{flags['high_amplitude']} | {flags['amp_mad']} |"
        )
    lines += [
        "",
        "## Timings (s)",
        "",
        *[f"- {key}: {value}" for key, value in summary["timings_s"].items() if key != "per_recording_features"],
        "",
        "## Blockers",
        "",
        *([f"- {row['gate']}: {row['reason']}" for row in summary["blockers"]] or ["- none"]),
        "",
    ]
    return "\n".join(lines)
