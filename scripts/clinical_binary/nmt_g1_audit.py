#!/usr/bin/env python3
"""Gate G1 audit for NMT: match Zenodo Labels.csv to local BIDS recordings.

The audit is read-only. It checks that every `recordname` in the source
Labels.csv has exactly one local BIDS sidecar whose `OriginalFilename`
matches, that no IDs or sidecars are duplicated, and that both labels and
the subject grouping are usable. It optionally scans every EDF header to
record sampling-rate, channel and duration coverage.

Usage:
    PYTHONPATH=. uv run --locked --group multidataset \
      python -m scripts.clinical_binary.nmt_g1_audit \
        --bids-root /Volumes/EAGET/NMT \
        --labels-csv /Users/zinnia/research/dataset/nmt_source/zenodo-10909103/Labels.csv \
        --out docs/03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_g1_audit.json \
        --header-sample 24
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_labels(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"recordname", "label"}
    if not rows:
        raise ValueError(f"{path}: empty Labels.csv")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    for row in rows:
        row["recordname"] = row["recordname"].strip()
        row["label"] = row["label"].strip()
    return rows


def _read_sidecar(sub_dir: str) -> dict:
    subject = Path(sub_dir).name
    sidecars = sorted(glob.glob(f"{sub_dir}/eeg/*_eeg.json"))
    edfs = sorted(glob.glob(f"{sub_dir}/eeg/*_eeg.edf"))
    out = {"subject": subject, "n_sidecars": len(sidecars), "n_edfs": len(edfs)}
    if len(sidecars) != 1:
        out["error"] = f"expected 1 sidecar, found {len(sidecars)}"
        return out
    try:
        sidecar = json.loads(Path(sidecars[0]).read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - report, do not crash the audit
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["original_filename"] = str(sidecar.get("OriginalFilename", "")).strip()
    out["edf"] = Path(edfs[0]).name if len(edfs) == 1 else None
    out["recording_duration"] = sidecar.get("RecordingDuration")
    out["sampling_frequency"] = sidecar.get("SamplingFrequency")
    out["channel_count"] = sidecar.get("EEGChannelCount")
    return out


def scan_sidecars(bids_root: Path, workers: int = 16) -> list[dict]:
    sub_dirs = sorted(glob.glob(f"{bids_root}/sub-*"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_read_sidecar, sub_dirs))


def _header(row: dict) -> dict:
    import mne

    mne.set_log_level("ERROR")
    try:
        raw = mne.io.read_raw_edf(row["path"], preload=False, verbose="ERROR")
        duration = float(raw.n_times / raw.info["sfreq"])
        return {
            "subject": row["subject"],
            "sfreq": float(raw.info["sfreq"]),
            "n_samples": int(raw.n_times),
            "duration_s": round(duration, 3),
            "channels": list(raw.ch_names),
        }
    except Exception as exc:  # noqa: BLE001
        return {"subject": row["subject"], "error": f"{type(exc).__name__}: {exc}"}


def scan_headers(bids_root: Path, subjects: list[str], workers: int = 8) -> list[dict]:
    rows = [{"subject": s, "path": f"{bids_root}/{s}/eeg/{s}_task-clinical_eeg.edf"} for s in subjects]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_header, rows))


def _sidecar_summary(sidecars: list[dict]) -> dict:
    rows = [row for row in sidecars if "error" not in row]
    durations = sorted(float(row["recording_duration"]) for row in rows if row.get("recording_duration"))
    return {
        "sampling_frequency_counts": {
            str(key): value for key, value in sorted(Counter(row.get("sampling_frequency") for row in rows).items(), key=lambda kv: str(kv[0]))
        },
        "eeg_channel_count_counts": {
            str(key): value for key, value in sorted(Counter(row.get("channel_count") for row in rows).items(), key=lambda kv: str(kv[0]))
        },
        "recording_duration_s": {
            "n": len(durations),
            "min": durations[0] if durations else None,
            "median": durations[len(durations) // 2] if durations else None,
            "max": durations[-1] if durations else None,
            "total_hours": round(sum(durations) / 3600.0, 2) if durations else None,
        },
    }


def _demographics(rows: list[dict]) -> dict:
    genders = Counter(str(row.get("gender", "")).strip().lower() for row in rows)
    ages = []
    for row in rows:
        value = str(row.get("age", "")).strip()
        try:
            ages.append(float(value))
        except ValueError:
            continue
    ages.sort()
    return {
        "gender_counts": dict(sorted(genders.items())),
        "age_years": {
            "n": len(ages),
            "missing_or_na": len(rows) - len(ages),
            "min": ages[0] if ages else None,
            "median": ages[len(ages) // 2] if ages else None,
            "max": ages[-1] if ages else None,
        },
    }


def audit(bids_root: Path, labels_csv: Path, *, header_sample: int = 0) -> dict:
    started = time.time()
    rows = load_labels(labels_csv)
    sidecars = scan_sidecars(bids_root)

    label_by_name: dict[str, dict] = {}
    duplicate_labels = []
    for row in rows:
        if row["recordname"] in label_by_name:
            duplicate_labels.append(row["recordname"])
        label_by_name[row["recordname"]] = row

    by_original: dict[str, list[dict]] = {}
    sidecar_errors = [row for row in sidecars if "error" in row]
    for row in sidecars:
        if "error" in row:
            continue
        name = row.get("original_filename", "")
        if not name:
            row["error"] = "missing OriginalFilename"
            sidecar_errors.append(row)
            continue
        by_original.setdefault(name, []).append(row)
    duplicate_originals = {k: [r["subject"] for r in v] for k, v in by_original.items() if len(v) > 1}

    matched = {name: label_by_name[name] for name in by_original if name in label_by_name}
    labels_without_sidecar = sorted(set(label_by_name) - set(by_original))
    sidecars_without_label = sorted(set(by_original) - set(label_by_name))
    matched_subjects = {by_original[name][0]["subject"]: name for name in matched}

    # One subject must own exactly one recording for the subject grouping key to hold.
    subject_recordings = Counter(row["subject"] for row in sidecars if "error" not in row)
    multi_recording_subjects = {k: v for k, v in subject_recordings.items() if v > 1}

    matched_rows = [label_by_name[name] for name in matched]
    label_counts = Counter(row["label"] for row in rows)
    matched_label_counts = Counter(row["label"] for row in matched_rows)
    loc_counts = Counter(row.get("loc", "") for row in rows)
    matched_loc_counts = Counter(row.get("loc", "") for row in matched_rows)

    # Every matched subject owns one recording; count subjects per label.
    subjects_per_label = Counter(
        label_by_name[name]["label"] for name in matched_subjects.values()
    )

    passed = (
        not duplicate_labels
        and not duplicate_originals
        and not sidecar_errors
        and not labels_without_sidecar
        and not sidecars_without_label
        and not multi_recording_subjects
        and set(matched_label_counts) == {"normal", "abnormal"}
    )

    report = {
        "gate": "G1",
        "dataset": "nmt",
        "passed": passed,
        "labels_source": {
            "zenodo_doi": "10.5281/zenodo.10909103",
            "zip_member": "nmt_scalp_eeg_dataset/Labels.csv",
            "path": str(labels_csv),
            "sha256": sha256_file(labels_csv),
            "size_bytes": labels_csv.stat().st_size,
        },
        "bids_root": str(bids_root),
        "n_labels_rows": len(rows),
        "n_unique_recordnames": len(label_by_name),
        "n_bids_subjects": len(sidecars),
        "n_sidecars_read": len([row for row in sidecars if "error" not in row]),
        "n_matched": len(matched),
        "match_rate": round(len(matched) / len(set(label_by_name) | set(by_original)), 6),
        "matched_label_counts": dict(sorted(matched_label_counts.items())),
        "matched_loc_counts": dict(sorted(matched_loc_counts.items())),
        "subjects_per_label": dict(sorted(subjects_per_label.items())),
        "label_counts_all": dict(sorted(label_counts.items())),
        "loc_counts_all": dict(sorted(loc_counts.items())),
        "loc_counts_matched": dict(sorted(matched_loc_counts.items())),
        "duplicate_recordnames": sorted(set(duplicate_labels)),
        "duplicate_original_filenames": duplicate_originals,
        "labels_without_sidecar": labels_without_sidecar,
        "sidecars_without_label": sidecars_without_label,
        "sidecar_errors": sidecar_errors,
        "multi_recording_subjects": multi_recording_subjects,
        "sidecar_metadata": _sidecar_summary(sidecars),
        "demographics": _demographics(rows),
    }

    if header_sample:
        subjects = sorted(subject_recordings)
        stride = max(1, len(subjects) // header_sample)
        sampled = subjects[::stride][:header_sample]
        headers = scan_headers(bids_root, sampled)
        channel_sets = Counter(tuple(row["channels"]) for row in headers if "channels" in row)
        sfreqs = Counter(row["sfreq"] for row in headers if "sfreq" in row)
        durations = sorted(row["duration_s"] for row in headers if "duration_s" in row)
        report["edf_headers"] = {
            "n_scanned": len(headers),
            "errors": [row for row in headers if "error" in row],
            "sfreq_counts": {str(key): value for key, value in sorted(sfreqs.items())},
            "n_channels_counts": dict(sorted(Counter(len(row["channels"]) for row in headers if "channels" in row).items())),
            "channel_sets": [
                {"channels": list(channels), "n": count}
                for channels, count in channel_sets.most_common()
            ],
            "duration_s": {
                "min": durations[0] if durations else None,
                "median": durations[len(durations) // 2] if durations else None,
                "max": durations[-1] if durations else None,
                "total_hours": round(sum(durations) / 3600.0, 2) if durations else None,
            },
        }

    report["elapsed_s"] = round(time.time() - started, 1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NMT Labels.csv against local BIDS sidecars (G1)")
    parser.add_argument("--bids-root", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--header-sample",
        type=int,
        default=0,
        help="open this many evenly spaced EDFs to cross-check sidecar sfreq/channels (0 = skip)",
    )
    args = parser.parse_args()

    report = audit(args.bids_root, args.labels_csv, header_sample=args.header_sample)
    text = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    print(
        f"G1 {'PASS' if report['passed'] else 'FAIL'}: "
        f"matched {report['n_matched']} / {report['n_unique_recordnames']} "
        f"(labels {report['matched_label_counts']}, "
        f"unmatched labels {len(report['labels_without_sidecar'])}, "
        f"unmatched sidecars {len(report['sidecars_without_label'])}, "
        f"duplicates {len(report['duplicate_recordnames'])} / "
        f"{len(report['duplicate_original_filenames'])})"
    )


if __name__ == "__main__":
    main()
