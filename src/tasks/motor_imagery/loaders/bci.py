"""BCI Competition IV 2a/2b adapter: .mat trials anchored at cue onset."""

from __future__ import annotations

import collections
import tempfile
from pathlib import Path

import numpy as np

from src.common.preprocess.types import Inventory, RecordingInfo, SegmentData, UnitInfo, Window


def _subject_from_stem(stem: str) -> str:
    return stem[:3]


def _load_runs(path: Path):
    from scipy.io import loadmat

    data = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    return np.atleast_1d(data["data"])


def _trials(run) -> np.ndarray:
    return np.atleast_1d(run.trial).astype(int) if hasattr(run, "trial") else np.array([], dtype=int)


def _labels(run) -> np.ndarray:
    return np.atleast_1d(run.y).astype(int) if hasattr(run, "y") else np.array([], dtype=int)


def inventory(cfg: dict) -> Inventory:
    root = Path(cfg["root"])
    units: dict[str, dict] = {}
    recordings: list[RecordingInfo] = []
    exclusions: list[dict] = []
    for path in sorted(root.glob("[AB][0-9][0-9]T.mat")):
        subject = _subject_from_stem(path.stem)
        runs = _load_runs(path)
        class_counts = collections.Counter()
        n_trials = 0
        for run in runs:
            trials = _trials(run)
            labels = _labels(run)
            if len(trials) == 0:
                continue
            if len(trials) != len(labels):
                exclusions.append({"recording": path.stem, "reason": "trial/y length mismatch"})
                continue
            n_trials += len(trials)
            class_counts.update(int(v) for v in labels)
        if n_trials == 0:
            exclusions.append({"recording": path.stem, "reason": "no labelled trials"})
            continue
        unit = units.setdefault(subject, {"n_trials": 0, "classes": collections.Counter(), "recordings": 0})
        unit["n_trials"] += n_trials
        unit["classes"].update(class_counts)
        unit["recordings"] += 1
        labels = {"n_trials": n_trials}
        for class_id, name in cfg["labels"].items():
            labels[f"class_{name}"] = int(class_counts.get(int(class_id), 0))
        recordings.append(
            RecordingInfo(
                recording_id=path.stem,
                unit_id=subject,
                path=path,
                session=cfg.get("session_suffix", "T"),
                meta={"n_trials": n_trials},
            )
        )
    unit_infos = [
        UnitInfo(
            unit_id=subject,
            labels={
                "n_trials": info["n_trials"],
                "n_recordings": info["recordings"],
                **{f"class_{name}": int(info["classes"].get(int(class_id), 0)) for class_id, name in cfg["labels"].items()},
            },
            n_recordings=info["recordings"],
        )
        for subject, info in sorted(units.items())
    ]
    return Inventory(dataset=cfg["name"], units=unit_infos, recordings=recordings, exclusions=exclusions)


def check_recording(cfg: dict, rec: RecordingInfo) -> str | None:
    try:
        runs = _load_runs(rec.path)
        n_eeg = len(cfg["channels"])
        for run in runs:
            if len(_trials(run)) == 0:
                continue
            if np.asarray(run.X).shape[1] < n_eeg:
                return f"fewer than {n_eeg} columns in X"
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def load_recording(cfg: dict, rec: RecordingInfo) -> list[SegmentData]:
    runs = _load_runs(rec.path)
    n_eeg = len(cfg["channels"])
    segments = []
    for run_idx, run in enumerate(runs):
        trials = _trials(run)
        labels = _labels(run)
        if len(trials) == 0:
            continue
        if len(trials) != len(labels):
            raise ValueError(f"{rec.recording_id} run {run_idx}: trial/y length mismatch")
        x = np.asarray(run.X, dtype=np.float32)
        if x.shape[1] < n_eeg:
            raise ValueError(f"{rec.recording_id} run {run_idx}: X has {x.shape[1]} columns < {n_eeg}")
        segments.append(
            SegmentData(
                segment_id=f"r{run_idx:02d}",
                data=np.ascontiguousarray(x[:, :n_eeg].T),
                sfreq=float(run.fs),
                channel_names=tuple(cfg["channels"]),
                meta={
                    "trials_1based": trials.tolist(),
                    "labels_1based": labels.tolist(),
                    "native_sfreq": float(run.fs),
                    "classes": [str(c) for c in np.atleast_1d(run.classes)],
                },
            )
        )
    return segments


def build_windows(cfg: dict, rec: RecordingInfo, segments: list[dict]) -> list[Window]:
    sfreq = int(cfg["sfreq"])
    tmin = float(cfg["window"]["tmin_s"])
    tmax = float(cfg["window"]["tmax_s"])
    label_names = {int(k): str(v) for k, v in cfg["labels"].items()}
    windows = []
    for seg in segments:
        meta = seg["meta"]
        native_sfreq = float(meta["native_sfreq"])
        n_samples = int(seg["n_samples"])
        for trial, label in zip(meta["trials_1based"], meta["labels_1based"]):
            t0 = (int(trial) - 1) / native_sfreq
            start = int(round((t0 + tmin) * sfreq))
            end = int(round((t0 + tmax) * sfreq))
            if start < 0 or end > n_samples or end <= start:
                continue
            windows.append(
                Window(
                    rec.recording_id,
                    seg["segment_id"],
                    rec.unit_id,
                    start,
                    end,
                    int(label),
                    label_names.get(int(label), str(label)),
                )
            )
    return windows


def _preserve_mne_config():
    from contextlib import contextmanager

    import mne

    @contextmanager
    def manager():
        keys = ("MNE_DATA", "MNE_DATASETS_BNCI_PATH")
        old = {key: mne.get_config(key) for key in keys}
        try:
            yield
        finally:
            for key, value in old.items():
                mne.set_config(key, value)

    return manager()


def verify_with_moabb(cfg: dict, subjects: list[str]) -> dict:
    """Load the same sessions through MOABB's dataset class and compare events.

    MOABB's BNCI URL mirrors to ``MNE-bnci-data/~bci/database/<set>`` while the
    local copy uses ``database/data-sets/<set>``.  A temporary symlink tree
    bridges the two without touching the read-only source disk.
    """
    import mne

    try:  # MOABB >= 1.5 splits bnci into a package
        from moabb.datasets.bnci.bnci_2014 import _load_data_001_2014, _load_data_004_2014
    except ModuleNotFoundError:  # MOABB 1.4.x keeps a single module
        from moabb.datasets.bnci import _load_data_001_2014, _load_data_004_2014

    mne.set_log_level("ERROR")
    root = Path(cfg["root"])
    loader = _load_data_001_2014 if cfg["name"] == "bci2a" else _load_data_004_2014
    results = []
    with _preserve_mne_config(), tempfile.TemporaryDirectory(prefix="moabb-bnci-") as tmp:
        base = Path(tmp) / "MNE-bnci-data"
        # 1.4.x mirrors "database/data-sets/<set>"; 1.5.x uses "~bci/database/<set>".
        for relative in (Path("database") / "data-sets", Path("~bci") / "database"):
            parent = base / relative
            parent.mkdir(parents=True, exist_ok=True)
            (parent / root.name).symlink_to(root)
        for subject in subjects:
            number = int(subject[1:])
            sessions = loader(subject=number, path=tmp, verbose=False)
            moabb_events = []
            moabb_channels = None
            moabb_sfreq = None
            # 2a groups six runs under one session; 2b lists each run as a session.
            for session_key, session_runs in sessions.items():
                if "train" not in session_key:
                    continue
                for run in session_runs.values():
                    if run is None:
                        continue
                    stim = "STI" if "STI" in run.ch_names else "stim"
                    events = mne.find_events(run, stim_channel=stim, verbose="ERROR")
                    moabb_events.append(events[:, 0].tolist())
                    moabb_channels = run.ch_names[: len(cfg["channels"])]
                    moabb_sfreq = float(run.info["sfreq"])
            rec = RecordingInfo(
                recording_id=f"{subject}T",
                unit_id=subject,
                path=root / f"{subject}T.mat",
            )
            segments = load_recording(cfg, rec)
            ours = [np.asarray(seg.meta["trials_1based"], dtype=int) - 1 for seg in segments]
            max_diff = None
            if len(ours) == len(moabb_events):
                diffs = [
                    int(np.max(np.abs(np.sort(a) - np.sort(b)))) if len(a) == len(b) else None
                    for a, b in zip(ours, moabb_events)
                ]
                if all(d is not None for d in diffs):
                    max_diff = max(diffs)
            results.append(
                {
                    "subject": subject,
                    "moabb_runs": len(moabb_events),
                    "our_segments": len(ours),
                    "trial_counts_match": [len(a) for a in ours] == [len(b) for b in moabb_events],
                    "max_event_sample_diff": max_diff,
                    "channels_match": moabb_channels == list(cfg["channels"]),
                    "sfreq_match": moabb_sfreq == float(cfg["native_sfreq"]),
                    "moabb_interval": [float(cfg["window"]["tmin_s"]), float(cfg["window"]["tmax_s"])],
                }
            )
    return {"dataset": cfg["name"], "subjects": results}
