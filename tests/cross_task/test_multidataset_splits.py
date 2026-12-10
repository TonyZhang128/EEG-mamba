from __future__ import annotations

import tempfile
from pathlib import Path

from src.common.preprocess.config import dataset_config, load_config
from src.common.preprocess.splits import (
    assert_disjoint,
    build_split,
    load_split,
    split_hash,
    write_split,
)
from src.common.preprocess.types import Inventory, UnitInfo


def _inventory(dataset: str, units: list[UnitInfo]) -> Inventory:
    return Inventory(dataset=dataset, units=units, recordings=[], exclusions=[])


def _chb_units() -> list[UnitInfo]:
    strata = ["high"] * 8 + ["mid"] * 8 + ["low"] * 7
    return [
        UnitInfo(f"chb{i:02d}", {"seizures": 10 - i, "stratum": strata[i]}, 10)
        for i in range(23)
    ]


def _hmc_units() -> list[UnitInfo]:
    stages = ["N2"] * 111 + ["W"] * 26 + ["N3"] * 11 + ["N1"] * 3
    return [
        UnitInfo(f"SN{i:03d}", {"dominant_stage": stage, "n_epochs": 100}, 1)
        for i, stage in enumerate(stages)
    ]


def _cucovid_units() -> list[UnitInfo]:
    groups = ["Covid-19"] * 87 + ["Controls"] * 83
    return [UnitInfo(f"sub-{i:03d}", {"group": group}, 1) for i, group in enumerate(groups)]


def _bci_units() -> list[UnitInfo]:
    return [UnitInfo(f"A{i:02d}", {"n_trials": 288}, 1) for i in range(1, 10)]


def test_splits_are_disjoint_exact_and_unit_isolated() -> None:
    cases = [
        ("chbmit", _chb_units(), (16, 3, 4)),
        ("hmc", _hmc_units(), (106, 22, 23)),
        ("cucovid", _cucovid_units(), (118, 26, 26)),
        ("bci2a", _bci_units(), (6, 1, 2)),
    ]
    for name, units, expected in cases:
        cfg = load_config(dataset_config(name))
        split = build_split(cfg, _inventory(name, units))
        assert (len(split["train"]), len(split["val"]), len(split["test"])) == expected
        assert_disjoint(split)
        assert set(split["train"]) | set(split["val"]) | set(split["test"]) == {u.unit_id for u in units}
        assert split["sha256"]


def test_chb_test_covers_each_seizure_burden_stratum() -> None:
    cfg = load_config("configs/seizure/chbmit.yaml")
    split = build_split(cfg, _inventory("chbmit", _chb_units()))
    assert set(split["strata"]["test"]) == {"high", "mid", "low"}


def test_hmc_rare_dominant_stage_stays_in_train() -> None:
    cfg = load_config("configs/sleep/hmc.yaml")
    split = build_split(cfg, _inventory("hmc", _hmc_units()))
    assert "N1" not in split["strata"]["test"]
    assert "N1" not in split["strata"]["val"]
    assert split["strata"]["train"]["N1"] == 3


def test_split_hash_is_semantic_not_timestamped() -> None:
    cfg = load_config("configs/motor_imagery/bci2a.yaml")
    split = build_split(cfg, _inventory("bci2a", _bci_units()))
    digest = split_hash(split)
    split["created_utc"] = "2099-01-01T00:00:00Z"
    assert split_hash(split) == digest


def test_split_roundtrip_and_hash() -> None:
    cfg = load_config("configs/motor_imagery/bci2a.yaml")
    split = build_split(cfg, _inventory("bci2a", _bci_units()))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fold-0.json"
        write_split(path, split)
        loaded = load_split(path)
        assert loaded["sha256"] == split["sha256"]
        assert loaded["train"] == split["train"]
