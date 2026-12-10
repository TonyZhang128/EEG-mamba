"""Configuration loading and path conventions for EXP-035."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_BANDS = {
    "delta": [0.5, 4.0],
    "theta": [4.0, 8.0],
    "alpha": [8.0, 14.0],
    "beta": [14.0, 30.0],
    "gamma": [30.0, 45.0],
}

DATASET_CONFIGS = {
    "deap": "configs/emotion/deap.yaml",
    "chbmit": "configs/seizure/chbmit.yaml",
    "hmc": "configs/sleep/hmc.yaml",
    "cucovid": "configs/clinical_binary/cucovid.yaml",
    "bci2a": "configs/motor_imagery/bci2a.yaml",
    "bci2b": "configs/motor_imagery/bci2b.yaml",
    "nmt": "configs/clinical_binary/nmt.yaml",
}


def dataset_config(name: str, root: Path | None = None) -> Path:
    try:
        rel = DATASET_CONFIGS[name]
    except KeyError as exc:
        raise KeyError(
            f"unknown dataset {name!r}; available: {sorted(DATASET_CONFIGS)}"
        ) from exc
    return (root or PROJECT_ROOT) / rel


REQUIRED_KEYS = (
    "name",
    "root",
    "output_root",
    "store_id",
    "unit",
    "sfreq",
    "channels",
    "notch_hz",
)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    if cfg.get("blocked"):
        cfg.setdefault("features", {})
        cfg["_config_path"] = str(path)
        cfg["_config_sha256"] = sha256_text(canonical_json(_strip_private(cfg)))
        return cfg
    missing = [key for key in REQUIRED_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    cfg.setdefault("window", {})
    cfg.setdefault("split", {})
    cfg.setdefault("pilot", {"n_recordings": 3})
    cfg.setdefault("features", {})
    cfg["features"].setdefault("bands", DEFAULT_BANDS)
    cfg["features"].setdefault("welch_nperseg", 256)
    cfg["features"].setdefault("log_floor", 1e-30)
    cfg["features"].setdefault("zscore_eps", 1e-6)
    cfg["features"].setdefault("hjorth_eps", 1e-12)
    cfg["features"].setdefault("b1", True)
    cfg["features"].setdefault("b1a", True)
    cfg["features"].setdefault("b3", False)
    if "duration_s" not in cfg["window"]:
        raise ValueError(f"{path}: window.duration_s is required")
    if "target_sfreq" in cfg and int(cfg["target_sfreq"]) != int(cfg["sfreq"]):
        raise ValueError("target_sfreq and sfreq disagree")
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_text(canonical_json(_strip_private(cfg)))
    return cfg


def _strip_private(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def with_overrides(cfg: dict, **updates) -> dict:
    """Return a copy with updated public fields and a recomputed config hash."""
    new = dict(cfg)
    new.update(updates)
    new["_config_sha256"] = sha256_text(canonical_json(_strip_private(new)))
    return new


def dataset_dir(cfg: dict) -> Path:
    return Path(cfg["output_root"]) / cfg["name"]


def store_dir(cfg: dict) -> Path:
    return dataset_dir(cfg) / "store" / cfg["store_id"]


def store_path(cfg: dict) -> Path:
    return store_dir(cfg) / "eeg.zarr"


def run_dir(cfg: dict, run_id: str) -> Path:
    return PROJECT_ROOT / "runs" / run_id


def full_preprocess_dir(cfg: dict, run_id: str) -> Path:
    if cfg["name"] == "bci2a":
        return dataset_dir(cfg) / "preprocessed" / run_id
    return run_dir(cfg, run_id)


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
