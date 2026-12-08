"""Dataset splits written before any fitted preprocessing step.

Splits operate on independent units only (patient/subject), never on
recordings or windows.  One split file per fold; the pilot uses fold 0.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from .config import read_json, sha256_text, write_json
from .types import Inventory, UnitInfo


def split_hash(split: dict) -> str:
    """Semantic identity of the split; timestamps are excluded."""
    body = {k: v for k, v in split.items() if k not in ("sha256", "created_utc")}
    return sha256_text(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False))


def _allocate(sizes: dict[str, int], total: int, cap: dict[str, int] | None = None) -> dict[str, int]:
    """Largest-remainder allocation with per-stratum caps."""
    if total == 0:
        return {key: 0 for key in sizes}
    n = sum(sizes.values())
    if total > n:
        raise ValueError(f"cannot allocate {total} from {n} units")
    cap = cap or {key: size for key, size in sizes.items()}
    quota = {key: total * size / n for key, size in sizes.items()}
    alloc = {key: int(np.floor(quota[key])) for key in sizes}
    alloc = {key: min(value, cap[key]) for key, value in alloc.items()}
    while sum(alloc.values()) < total:
        candidates = [key for key in sizes if alloc[key] < cap[key]]
        if not candidates:
            raise ValueError(f"cannot allocate {total} units under caps {cap}")
        key = max(candidates, key=lambda k: (quota[k] - alloc[k], k))
        alloc[key] += 1
    while sum(alloc.values()) > total:
        candidates = [key for key in sizes if alloc[key] > 0]
        key = min(candidates, key=lambda k: (quota[k] - alloc[k], k))
        alloc[key] -= 1
    return alloc


def build_split(cfg: dict, inventory: Inventory) -> dict:
    spec = cfg["split"]
    units = sorted(inventory.units, key=lambda u: u.unit_id)
    if not units:
        raise ValueError(f"{cfg['name']}: inventory has no units")
    seed = int(spec.get("seed", 42))
    n_test = int(spec["test"])
    n_val = int(spec.get("val", 0))
    n_train = int(spec["train"]) if spec.get("train") is not None else len(units) - n_test - n_val
    if n_train + n_val + n_test != len(units):
        raise ValueError(
            f"{cfg['name']}: split sizes {n_train}/{n_val}/{n_test} do not sum to {len(units)} units"
        )

    stratify_by = spec.get("stratify_by")
    groups: dict[str, list[UnitInfo]] = {}
    for unit in units:
        groups.setdefault(_stratum(unit, stratify_by), []).append(unit)
    if stratify_by and len(groups) < 2:
        raise ValueError(f"{cfg['name']}: stratify_by={stratify_by!r} produced a single stratum")

    sizes = {key: len(value) for key, value in groups.items()}
    test_alloc = _allocate(sizes, n_test, cap={key: max(0, size - 1) for key, size in sizes.items()})
    remaining = {key: size - test_alloc[key] for key, size in sizes.items()}
    val_alloc = _allocate(
        remaining,
        n_val,
        cap={key: max(0, remaining[key] - 1) for key in remaining},
    )

    rng = np.random.default_rng(seed)
    train_ids, val_ids, test_ids = [], [], []
    for stratum in sorted(groups):
        members = sorted(groups[stratum], key=lambda u: u.unit_id)
        order = rng.permutation(len(members))
        members = [members[i] for i in order]
        test_ids.extend(u.unit_id for u in members[: test_alloc[stratum]])
        val_ids.extend(
            u.unit_id for u in members[test_alloc[stratum] : test_alloc[stratum] + val_alloc[stratum]]
        )
        train_ids.extend(u.unit_id for u in members[test_alloc[stratum] + val_alloc[stratum] :])

    if len(train_ids) != n_train or len(val_ids) != n_val or len(test_ids) != n_test:
        raise RuntimeError(
            f"{cfg['name']}: unexpected split sizes {len(train_ids)}/{len(val_ids)}/{len(test_ids)}"
        )

    by_id = {u.unit_id: u for u in units}
    split = {
        "dataset": cfg["name"],
        "unit": cfg["unit"],
        "kind": spec.get("kind", "stratified_units"),
        "seed": seed,
        "fold": 0,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
        "label_counts": {
            "train": _aggregate([by_id[u] for u in train_ids]),
            "val": _aggregate([by_id[u] for u in val_ids]),
            "test": _aggregate([by_id[u] for u in test_ids]),
        },
        "strata": {
            "train": _strata_counts([by_id[u] for u in train_ids], stratify_by),
            "val": _strata_counts([by_id[u] for u in val_ids], stratify_by),
            "test": _strata_counts([by_id[u] for u in test_ids], stratify_by),
        },
        "unit_labels": {u.unit_id: by_id[u.unit_id].labels for u in units},
    }
    split["sha256"] = split_hash(split)
    return split


def _stratum(unit: UnitInfo, key: str | None) -> str:
    if not key:
        return "all"
    if key not in unit.labels:
        raise ValueError(f"{unit.unit_id}: missing split stratum {key!r}")
    return str(unit.labels[key])


def _aggregate(units: list[UnitInfo]) -> dict:
    out: dict = {}
    for unit in units:
        for key, value in unit.labels.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = out.get(key, 0) + value
            else:
                out.setdefault(key, {})
                out[key][str(value)] = out[key].get(str(value), 0) + 1
    return out


def _strata_counts(units: list[UnitInfo], key: str | None) -> dict:
    counts: dict[str, int] = {}
    for unit in units:
        s = _stratum(unit, key)
        counts[s] = counts.get(s, 0) + 1
    return dict(sorted(counts.items()))


def write_split(path, split: dict) -> None:
    write_json(path, split)
    path.with_suffix(".sha256").write_text(split["sha256"] + "\n", encoding="utf-8")


def load_split(path, verify: bool = True) -> dict:
    split = read_json(path)
    if verify and split.get("sha256") != split_hash(split):
        raise RuntimeError(f"{path}: split SHA-256 does not match its content")
    return split


def assert_disjoint(split: dict) -> None:
    sets = [set(split["train"]), set(split["val"]), set(split["test"])]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise RuntimeError(f"{split['dataset']}: split units overlap")
