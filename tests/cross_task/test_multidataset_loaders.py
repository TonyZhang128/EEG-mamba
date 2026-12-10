from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import pytest

from src.common.preprocess.types import RecordingInfo
from src.common.preprocess.windows import chb_label, grid_starts
from src.registry import bci, chbmit, cucovid, hmc, nmt


def test_chb_summary_parses_both_seizure_formats() -> None:
    text = """File Name: chb01_01.edf
Number of Seizures in File: 0
File Name: chb01_02.edf
Number of Seizures in File: 2
Seizure Start Time: 100 seconds
Seizure End Time: 130 seconds
Seizure 2 Start Time: 200 seconds
Seizure 2 End Time: 220 seconds
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "chb01-summary.txt"
        path.write_text(text, encoding="utf-8")
        parsed = chbmit._parse_summary(path)
    assert parsed["chb01_01.edf"] == []
    assert parsed["chb01_02.edf"] == [[100.0, 130.0], [200.0, 220.0]]


def test_chb_window_label_rule() -> None:
    assert chb_label(0, 512, [(200, 500)], win_samples=512, negative_gap_samples=7680) == (1, "seizure")
    assert chb_label(0, 512, [(9000, 9100)], win_samples=512, negative_gap_samples=7680) == (0, "non-seizure")
    assert chb_label(0, 512, [(450, 500)], win_samples=512, negative_gap_samples=7680) is None
    assert chb_label(0, 512, [], win_samples=512, negative_gap_samples=7680) == (0, "non-seizure")
    assert list(grid_starts(2000, 512, 256)) == [0, 256, 512, 768, 1024, 1280]


def test_cucovid_closed_intervals_split_on_discontinuity() -> None:
    cfg = {
        "events": {"closed": "ojos cerrados", "open": "ojos abiertos", "gap_events": ["discontinuity"]}
    }
    events = [
        {"onset_s": 0.0, "trial_type": "ojos cerrados"},
        {"onset_s": 5.0, "trial_type": "discontinuity"},
        {"onset_s": 6.0, "trial_type": "ojos cerrados"},
        {"onset_s": 10.0, "trial_type": "ojos abiertos"},
        {"onset_s": 20.0, "trial_type": "ojos cerrados"},
    ]
    assert cucovid.closed_intervals(events, 30.0, cfg) == [(0.0, 5.0), (6.0, 10.0), (20.0, 30.0)]


def _cucovid_events() -> dict:
    return {
        "closed": "ojos cerrados",
        "open": "ojos abiertos",
        "gap_events": ["discontinuity"],
        "photic": ["photic stimulation"],
        "photic_markers": ["fotoestimulacion"],
        "recovery": ["recuperacion"],
        "other_events": ["LLAMANDO"],
    }


def test_cucovid_excludes_photic_and_recovery() -> None:
    cfg = {"events": _cucovid_events()}
    events = [
        {"onset_s": 0.0, "trial_type": "ojos cerrados"},
        {"onset_s": 20.0, "trial_type": "photic stimulation"},
        {"onset_s": 21.0, "trial_type": "photic stimulation"},
        {"onset_s": 25.0, "trial_type": "fotoestimulacion"},
        {"onset_s": 40.0, "trial_type": "recuperacion"},
        {"onset_s": 60.0, "trial_type": "ojos abiertos"},
    ]
    blocks = cucovid._photic_blocks(events, cfg, 60.0)
    assert blocks == [
        {
            "start": 20.0,
            "end": 60.0,
            "recovery_start": 40.0,
            "verifiable": True,
            "isolated": False,
            "n_flashes": 2,
        }
    ]
    rest, unverifiable = cucovid.rest_intervals([(0.0, 60.0)], blocks)
    assert unverifiable == []
    assert rest == [(0.0, 20.0)]


def test_cucovid_recovery_start_extends_to_edf_end_without_open() -> None:
    cfg = {"events": _cucovid_events()}
    events = [
        {"onset_s": 0.0, "trial_type": "ojos cerrados"},
        {"onset_s": 20.0, "trial_type": "photic stimulation"},
        {"onset_s": 21.0, "trial_type": "photic stimulation"},
        {"onset_s": 40.0, "trial_type": "recuperacion"},
    ]
    blocks = cucovid._photic_blocks(events, cfg, 90.0)
    assert blocks[0]["recovery_start"] == 40.0
    assert blocks[0]["end"] == 90.0
    rest, _ = cucovid.rest_intervals([(0.0, 90.0)], blocks)
    assert rest == [(0.0, 20.0)]


def test_cucovid_drops_segment_when_photic_end_unverifiable() -> None:
    cfg = {"events": _cucovid_events()}
    events = [
        {"onset_s": 0.0, "trial_type": "ojos cerrados"},
        {"onset_s": 20.0, "trial_type": "photic stimulation"},
        {"onset_s": 21.0, "trial_type": "photic stimulation"},
    ]
    blocks = cucovid._photic_blocks(events, cfg, 60.0)
    assert blocks[0]["verifiable"] is False
    rest, unverifiable = cucovid.rest_intervals([(0.0, 60.0)], blocks)
    assert rest == []
    assert len(unverifiable) == 1


def test_hmc_crosscheck_counts_missing_and_extra() -> None:
    edf = [{"label": "W", "onset_s": 0.0}, {"label": "N1", "onset_s": 30.0}]
    txt = [{"label": "W", "onset_s": 0.0}, {"label": "N2", "onset_s": 60.0}]
    out = hmc._crosscheck(edf, txt)
    assert out["n_matched"] == 1
    assert out["n_missing_in_txt"] == 1
    assert out["n_extra_in_txt"] == 1


def test_bci_windows_are_anchored_at_cue() -> None:
    cfg = {
        "sfreq": 128,
        "window": {"tmin_s": 2.0, "tmax_s": 6.0},
        "labels": {1: "left_hand", 2: "right_hand"},
    }
    rec = RecordingInfo("A01T", "A01", Path("/tmp/A01T.mat"))
    segments = [
        {
            "segment_id": "r03",
            "n_samples": 10000,
            "meta": {"trials_1based": [251], "labels_1based": [1], "native_sfreq": 250.0},
        }
    ]
    windows = bci.build_windows(cfg, rec, segments)
    assert len(windows) == 1
    assert windows[0].start == 384  # (251-1)/250 + 2 s, at 128 Hz
    assert windows[0].end == 896
    assert windows[0].label_name == "left_hand"


def _write_nmt_fixture(tmp: Path, labels: list[tuple[str, str]], sidecars: list[tuple[str, str]]) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    csv_path = tmp / "Labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["recordname", "label", "age", "gender", "loc"])
        for recordname, label in labels:
            writer.writerow([recordname, label, "n/a", "n/a", "train"])
    root = tmp / "bids"
    for subject, original in sidecars:
        eeg = root / subject / "eeg"
        eeg.mkdir(parents=True)
        (eeg / f"{subject}_task-clinical_eeg.edf").write_bytes(b"")
        (eeg / f"{subject}_task-clinical_eeg.json").write_text(
            json.dumps({"OriginalFilename": original}), encoding="utf-8"
        )
    return {
        "name": "nmt",
        "root": str(root),
        "labels_csv": str(csv_path),
        "labels": {0: "normal", 1: "abnormal"},
        "sfreq": 128,
        "channels": ["FP1", "FP2"],
        "window": {"duration_s": 4.0, "step_s": 2.0},
        "inventory_workers": 2,
    }


def test_nmt_inventory_matches_recordname_to_original_filename(tmp_path: Path) -> None:
    cfg = _write_nmt_fixture(
        tmp_path,
        labels=[("0000001.edf", "normal"), ("0000002.edf", "abnormal"), ("0000003.edf", "abnormal")],
        sidecars=[("sub-0001", "0000001.edf"), ("sub-0002", "0000002.edf"), ("sub-0003", "0000003.edf")],
    )
    inv = nmt.inventory(cfg)
    assert len(inv.units) == 3 and len(inv.recordings) == 3
    assert inv.audit["n_matched"] == 3
    assert inv.audit["match_rate"] == 1.0
    assert inv.audit["label_counts"] == {"abnormal": 2, "normal": 1}
    assert inv.audit["unmatched_labels"] == []
    labels = {unit.unit_id: unit.labels["label"] for unit in inv.units}
    assert labels == {"sub-0001": "normal", "sub-0002": "abnormal", "sub-0003": "abnormal"}
    assert inv.recordings[0].meta["original_filename"] == "0000001.edf"


def test_nmt_inventory_rejects_duplicate_original_filename(tmp_path: Path) -> None:
    cfg = _write_nmt_fixture(
        tmp_path,
        labels=[("0000001.edf", "normal")],
        sidecars=[("sub-0001", "0000001.edf"), ("sub-0002", "0000001.edf")],
    )
    with pytest.raises(ValueError, match="duplicate OriginalFilename"):
        nmt.inventory(cfg)


def test_nmt_inventory_rejects_duplicate_recordname(tmp_path: Path) -> None:
    csv_path = tmp_path / "Labels.csv"
    csv_path.write_text(
        "recordname,label,age,gender,loc\n0000001.edf,normal,n/a,n/a,train\n"
        "0000001.edf,abnormal,n/a,n/a,train\n",
        encoding="utf-8",
    )
    cfg = _write_nmt_fixture(
        tmp_path / "x",
        labels=[("0000001.edf", "normal")],
        sidecars=[("sub-0001", "0000001.edf")],
    )
    cfg["labels_csv"] = str(csv_path)
    with pytest.raises(ValueError, match="duplicate recordnames"):
        nmt.inventory(cfg)


def test_nmt_inventory_rejects_wrong_labels_sha256(tmp_path: Path) -> None:
    cfg = _write_nmt_fixture(
        tmp_path,
        labels=[("0000001.edf", "normal")],
        sidecars=[("sub-0001", "0000001.edf")],
    )
    cfg["labels_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not match labels_sha256"):
        nmt.inventory(cfg)


def test_nmt_windows_use_recording_level_label(tmp_path: Path) -> None:
    cfg = _write_nmt_fixture(
        tmp_path,
        labels=[("0000001.edf", "abnormal")],
        sidecars=[("sub-0001", "0000001.edf")],
    )
    rec = RecordingInfo(
        "sub-0001", "sub-0001", Path("/tmp/sub-0001.edf"), meta={"label": "abnormal", "label_index": 1}
    )
    windows = nmt.build_windows(cfg, rec, [{"segment_id": "0", "n_samples": 1280, "meta": {}}])
    assert [w.start for w in windows] == [0, 256, 512, 768]
    assert {w.end - w.start for w in windows} == {512}
    assert all(w.label == 1 and w.label_name == "abnormal" for w in windows)


def test_hmc_windows_use_edf_annotation_duration() -> None:
    cfg = {
        "sfreq": 128,
        "window": {"duration_s": 30.0},
        "labels": {"W": "Sleep stage W", "N1": "Sleep stage N1"},
    }
    rec = RecordingInfo("SN001", "SN001", Path("/tmp/SN001.edf"))
    segments = [
        {
            "segment_id": "0",
            "n_samples": 12800,
            "meta": {"stage_annotations": [{"onset_s": 0.0, "duration_s": 30.0, "label": "W"}]},
        }
    ]
    windows = hmc.build_windows(cfg, rec, segments)
    assert len(windows) == 1
    assert windows[0].start == 0 and windows[0].end == 3840
    assert windows[0].label_name == "W"
