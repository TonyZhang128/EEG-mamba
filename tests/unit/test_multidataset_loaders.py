from __future__ import annotations

import tempfile
from pathlib import Path

from src.preprocess.loaders import bci, chbmit, cucovid, hmc
from src.preprocess.types import RecordingInfo
from src.preprocess.windows import chb_label, grid_starts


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
