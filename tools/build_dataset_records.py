#!/usr/bin/env python3
"""Generate the dataset catalog and per-dataset records.

Outputs:
  /Users/zinnia/research/dataset/catalog.csv
  /Users/zinnia/research/dataset/<id>/dataset_description.json
  /Users/zinnia/research/dataset/<id>/manifest.csv
  /Users/zinnia/research/dataset/<id>/README.md
  /Users/zinnia/research/dataset/<id>/raw -> source path (if missing)

The script is deliberately conservative: it never deletes data, and it only
hashes small metadata files. Store integrity uses the SHA-256 already recorded
in store_manifest.json; raw directories on the read-only USB volume are listed
without a directory checksum.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path("/Users/zinnia/research/dataset")
CATALOG = DATASET_ROOT / "catalog.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def du_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    out = subprocess.check_output(["du", "-sk", str(path)], text=True).strip()
    return int(out.split()[0]) * 1024


def ensure_symlink(link: Path, target: str) -> None:
    if link.is_symlink():
        if os.readlink(link) != target:
            link.unlink()
            link.symlink_to(target)
        return
    if link.exists():
        raise RuntimeError(f"{link} exists and is not a symlink; refusing to replace")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


DATASETS = [
    {
        "id": "deap",
        "name": "DEAP",
        "root": DATASET_ROOT / "DEAP",
        "raw": DATASET_ROOT / "DEAP/data_preprocessed_matlab",
        "raw_link_target": "data_preprocessed_matlab",
        "task": "valence / arousal binary",
        "unit": "subject",
        "n_units": 32,
        "channels": 32,
        "native_sfreq": 128,
        "sfreq": 128,
        "window_s": 1.0,
        "step_s": 1.0,
        "split": "subject-dependent 24/8/8; subject-independent 20/6/6",
        "split_sha256": "",
        "store_id": "deap-processed-cache",
        "store_path": DATASET_ROOT / "DEAP/deap",
        "store_sha256": "1ee9a1d32baf60effefb167a7520288128961d80b4e7c04f0d17c79cfcd3d6df",
        "status": "complete: 180 formal runs (BP-001 v2.0); v2.1/v2.2 add Conformer/FAT/EEGMamba",
        "source": "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/",
        "license": "Academic research only; EULA required; redistribution restricted",
        "license_url": "https://www.eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf",
        "redistributable": False,
        "version": "preprocessed s01.mat-s32.mat",
        "retrieved": "2026-11-27",
        "exclusions": "Original 512 Hz BDF not present; 32 EEG + 8 peripheral, only 32 EEG used. Label rule low <=5 / high >5: valence 572/708 (16 equal 5), arousal 543/737 (17 equal 5).",
        "notes": "32 subjects x 40 trials; 60 s stimulus after 3 s baseline; 1 s windows.",
    },
    {
        "id": "chbmit",
        "name": "CHB-MIT",
        "root": DATASET_ROOT / "chbmit",
        "raw": Path("/Volumes/EAGET/CHB-MIT"),
        "raw_link_target": "/Volumes/EAGET/CHB-MIT",
        "task": "seizure vs non-seizure",
        "unit": "patient",
        "n_units": 22,
        "channels": 18,
        "native_sfreq": 256,
        "sfreq": 128,
        "window_s": 4.0,
        "step_s": 2.0,
        "split": "5-fold x 5-repeat grouped CV by patient (Primary 22)",
        "split_sha256": "b5267636a1b49f70a3d137e65d110ca31346c40b814ffda10f2485a233cf30e4",
        "store_id": "chbmit-primary-v1",
        "store_path": DATASET_ROOT / "chbmit/store/chbmit-primary-v1",
        "store_sha256": "af160791871ccc3c1f071bd0e25b3d2da004b9bf8fc58aa3a1ad09d9c6fcc194",
        "status": "complete: Primary 22-patient 5x5 CV; chb09 Exploratory",
        "source": "https://physionet.org/content/chbmit/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
        "license_url": "https://physionet.org/content/chbmit/1.0.0/",
        "redistributable": True,
        "version": "1.0.0",
        "retrieved": "TODO",
        "exclusions": "chb09 62/139 seizure windows (44.6%) -> Exploratory; chb12_27/28/29 excluded (13 seizures); Primary A3 seizure retention 5,296/5,515 (96.0%).",
        "notes": "683/686 EDF map to 18 common bipolar leads; channel-level clipping mask requires >=9/18 valid channels.",
    },
    {
        "id": "hmc",
        "name": "HMC",
        "root": DATASET_ROOT / "hmc",
        "raw": Path("/Volumes/EAGET/HMC/recordings"),
        "raw_link_target": "/Volumes/EAGET/HMC/recordings",
        "task": "5-class sleep staging (W/N1/N2/N3/R)",
        "unit": "subject",
        "n_units": 151,
        "channels": 4,
        "native_sfreq": 256,
        "sfreq": 128,
        "window_s": 30.0,
        "step_s": 30.0,
        "split": "106/22/23 subject holdout, stratified by dominant stage",
        "split_sha256": "186600228517ec69724fcf45819807e7c25af0ad5a46056eba6b55e9b755c4fd",
        "store_id": "hmc-full-v1",
        "store_path": DATASET_ROOT / "hmc/store/hmc-full-v1",
        "store_sha256": "5f9705998edc9c289b936716f8111583f1b2ac02b98ebd113b76e91355fcd133",
        "status": "complete: formal B1",
        "source": "https://physionet.org/content/hmc-sleep-staging/1.1/",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "license_url": "https://physionet.org/content/hmc-sleep-staging/1.1/",
        "redistributable": True,
        "version": "1.1",
        "retrieved": "TODO",
        "exclusions": "SN032 retains 97/1188 epochs (8.2%) due to EDF clipping; kept with sensitivity analysis. W/N1 retention lower than N2/N3/R.",
        "notes": "4 EEG channels; 30 s epochs; annotations from _sleepscoring.edf.",
    },
    {
        "id": "cucovid",
        "name": "CUCOVID",
        "root": DATASET_ROOT / "cucovid",
        "raw": Path("/Volumes/EAGET/CUCOVID/BIDS"),
        "raw_link_target": "/Volumes/EAGET/CUCOVID/BIDS",
        "task": "COVID vs control",
        "unit": "subject",
        "n_units": 170,
        "channels": 21,
        "native_sfreq": 200,
        "sfreq": 128,
        "window_s": 4.0,
        "step_s": 2.0,
        "split": "118/26/26 subject holdout, stratified by group",
        "split_sha256": "ba31914e683ae6c0446df107f089be70c01605d78699f62d9975d8706f6f6c2b",
        "store_id": "cucovid-full-v1",
        "store_path": DATASET_ROOT / "cucovid/store/cucovid-full-v1",
        "store_sha256": "1bbad00475f1ffe944ae1b90b01b7abde5c0ca0107f8ec06639dfe83c55a1f22",
        "status": "complete: formal B1 (exploratory; test seen before freeze)",
        "source": "https://openneuro.org/datasets/ds008082/versions/1.0.0",
        "license": "CC0 1.0 (public domain dedication)",
        "license_url": "https://openneuro.org/datasets/ds008082/versions/1.0.0",
        "redistributable": True,
        "version": "ds008082 v1.0.0",
        "retrieved": "TODO",
        "exclusions": "Only eyes-closed rest; photic/recovery excluded; 13 COVID + 0 control with unverifiable boundaries; 2 controls without a 4 s closed-eye segment; LLAMANDO is a quality flag.",
        "notes": "170 evaluable subjects (87 COVID / 83 control); 36,270 windows.",
    },
    {
        "id": "bci2a",
        "name": "BCI Competition IV 2a",
        "root": DATASET_ROOT / "bci2a",
        "raw": Path("/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/001-2014"),
        "raw_link_target": "/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/001-2014",
        "task": "4-class motor imagery",
        "unit": "subject",
        "n_units": 9,
        "channels": 22,
        "native_sfreq": 250,
        "sfreq": 128,
        "window_s": 4.0,
        "step_s": 4.0,
        "split": "LOSO 9-fold",
        "split_sha256": "be6928ca7a2e2b4488d2a0dcd0de63c8101c391d8acf0d33d1458c61668dec28",
        "store_id": "bci2a-full-v1",
        "store_path": DATASET_ROOT / "bci2a/store/bci2a-full-v1",
        "preprocessed": "preprocessed",
        "store_sha256": "3462711509c1c46d1d63737d062b2937d9343ec9468207eabb60ff5e2afaa7ac",
        "status": "complete: formal LOSO",
        "source": "http://bnci-horizon-2020.eu/database/data-sets",
        "license": "Creative Commons Attribution No Derivatives 4.0 (CC BY-ND 4.0); check derivative redistribution",
        "license_url": "http://bnci-horizon-2020.eu/database/data-sets",
        "redistributable": False,
        "version": "1.0",
        "retrieved": "TODO",
        "exclusions": "A2 hard reject 0; amp_mad flags only.",
        "notes": "22 EEG channels; cue+[2,6] s; 2,592 windows (9 x 4 x 72).",
    },
    {
        "id": "bci2b",
        "name": "BCI Competition IV 2b",
        "root": DATASET_ROOT / "bci2b",
        "raw": Path("/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/004-2014"),
        "raw_link_target": "/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/004-2014",
        "task": "2-class motor imagery (left/right hand)",
        "unit": "subject",
        "n_units": 9,
        "channels": 3,
        "native_sfreq": 250,
        "sfreq": 128,
        "window_s": 4.5,
        "step_s": 4.5,
        "split": "LOSO 9-fold",
        "split_sha256": "de2b7bdec5e285f9407b1bf7bf5ea8a7f216d06e0a520a19e7d8e0473507b071",
        "store_id": "bci2b-full-v1",
        "store_path": DATASET_ROOT / "bci2b/store/bci2b-full-v1",
        "store_sha256": "a6fd32760e4f1342c86ba36d6bec949e3019b02084acc8b689c17b47cb2a23a6",
        "status": "complete: formal LOSO",
        "source": "http://bnci-horizon-2020.eu/database/data-sets",
        "license": "Creative Commons Attribution No Derivatives 4.0 (CC BY-ND 4.0); check derivative redistribution",
        "license_url": "http://bnci-horizon-2020.eu/database/data-sets",
        "redistributable": False,
        "version": "1.0",
        "retrieved": "TODO",
        "exclusions": "A2 hard reject 0; amp_mad flags only.",
        "notes": "C3/Cz/C4 only; cue+[3,7.5] s; 3,680 windows.",
    },
    {
        "id": "nmt",
        "name": "NMT",
        "root": DATASET_ROOT / "nmt",
        "raw": Path("/Volumes/EAGET/NMT"),
        "raw_link_target": "/Volumes/EAGET/NMT",
        "task": "normal vs abnormal (recording-level)",
        "unit": "recording",
        "n_units": 2417,
        "channels": 19,
        "native_sfreq": 200,
        "sfreq": 128,
        "window_s": 4.0,
        "step_s": 2.0,
        "split": "1692/363/362 subject holdout, stratified by label",
        "split_sha256": "5e3d0ee7b0ce6665e227d6038f7a87cda40c349a7201e274dbf0708d0cde85d8",
        "store_id": "nmt-full-v1",
        "store_path": DATASET_ROOT / "nmt/store/nmt-full-v1",
        "store_sha256": "0a9b401382aa617baad58ea86c7680ff8839488667474ecab0d9860f6fc56f2e",
        "status": "partial: seed 42 formal B1; seeds 43/44 pending",
        "source": "https://zenodo.org/records/10909103",
        "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
        "license_url": "https://zenodo.org/records/10909103",
        "redistributable": True,
        "version": "Zenodo 10909103",
        "retrieved": "2026-12-08",
        "exclusions": "1 train recording (3.685 s) has no 4 s window (1400/1401 sliceable); 2002 normal / 415 abnormal; unit_scale=1000 (mV->uV); use_edf_rails=false.",
        "notes": "19 EEG channels; 877,202 windows; A2/A3 retain 100%.",
    },
]


def raw_target(spec: dict) -> str:
    return spec["raw_link_target"]


def write_description(spec: dict) -> None:
    desc = {
        "Schema": "eeg-mamba-dataset-description-v1",
        "DatasetID": spec["id"],
        "Name": spec["name"],
        "Task": spec["task"],
        "Unit": spec["unit"],
        "NUnits": spec["n_units"],
        "Channels": spec["channels"],
        "NativeSamplingRate": spec["native_sfreq"],
        "SamplingRate": spec["sfreq"],
        "WindowSeconds": spec["window_s"],
        "StepSeconds": spec["step_s"],
        "Split": spec["split"],
        "SplitSHA256": spec["split_sha256"],
        "StoreID": spec["store_id"],
        "StoreSHA256": spec["store_sha256"],
        "StoreChecksumScope": (
            "aggregate of s01.mat-s32.mat"
            if spec["id"] == "deap"
            else "store_manifest.json store_sha256"
        ),
        "Source": spec["source"],
        "SourceRoot": str(spec["raw"]),
        "License": spec["license"],
        "LicenseURL": spec["license_url"],
        "Redistributable": spec["redistributable"],
        "Version": spec["version"],
        "Retrieved": spec["retrieved"],
        "Status": spec["status"],
        "GeneratedBy": {
            "Name": "EEG-mamba preprocessing",
            "Method": "M-010 multidataset preprocessing",
            "Code": "src/common/preprocess/, scripts/cross_task/multidataset_pilot.py",
        },
        "Manifest": "manifest.csv",
        "README": "README.md",
        "Exclusions": spec["exclusions"],
        "Notes": spec["notes"],
    }
    if "preprocessed" in spec:
        desc["Preprocessed"] = f"{spec['preprocessed']}/"
    out = spec["root"] / "dataset_description.json"
    out.write_text(json.dumps(desc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_readme(spec: dict) -> None:
    store_display = "../../DEAP/deap" if spec["id"] == "deap" else f"store/{spec['store_id']}/"
    preprocessed = spec.get("preprocessed")
    output_dir = f"{preprocessed}/" if preprocessed else "runs/"
    preprocessing_note = ""
    if preprocessed:
        preprocessing_note = (
            "\n`preprocessed/` contains window indexes, feature tables, quality masks, "
            "and subject splits for model input. Experiment results and run logs are "
            "in [EEG-mamba/runs](../../EEG-mamba/runs/).\n"
        )
    text = f"""# {spec['name']}

- Dataset ID: `{spec['id']}`
- Task: {spec['task']}
- Unit: `{spec['unit']}` (n = {spec['n_units']})
- Channels: {spec['channels']} EEG
- Sampling: {spec['native_sfreq']} → {spec['sfreq']} Hz
- Window: {spec['window_s']} s / step {spec['step_s']} s
- Split: {spec['split']}
- Store: `{spec['store_id']}` ({spec['store_sha256'][:12]}…)
- Split SHA-256: `{spec['split_sha256'] or 'per-run'}`
- Status: {spec['status']}
- License: {spec['license']}

## Layout

```
{spec['id']}/
  dataset_description.json
  manifest.csv
  README.md
  raw -> {raw_target(spec)}
  {store_display}
  {output_dir}
```
{preprocessing_note}
## Preprocessing

Shared pipeline (M-010): read → channel select → 128 Hz resample → 0.5–45 Hz
zero-phase FIR → notch → artifact mask → window → per-window z-score. Arms:
A0 format baseline, A1 + filtering, A2 + artifact mask, A3 + z-score.
Features: B1 log band power + Hjorth; B1a log band power only; classifier
`StandardScaler` (train folds only) + `LinearSVC(C=1.0, class_weight='balanced')`.

## Exclusions and known issues

{spec['exclusions']}

## Source

{spec['source']}

## Notes

{spec['notes']}
"""
    (spec["root"] / "README.md").write_text(text, encoding="utf-8")


def write_manifest(spec: dict) -> None:
    root = spec["root"]
    rows = []

    def add(kind: str, path: str, target: str, sha: str, size: int, source: str, notes: str) -> None:
        rows.append(
            {
                "dataset_id": spec["id"],
                "kind": kind,
                "path": path,
                "target": target,
                "sha256": sha,
                "bytes": size,
                "source": source,
                "license": spec["license"],
                "notes": notes,
            }
        )

    add(
        "raw",
        "raw",
        raw_target(spec),
        "",
        0,
        spec["source"],
        "External read-only source; directory checksum not computed.",
    )

    if spec["id"] != "deap" and spec["store_path"].exists():
        add(
            "store",
            f"store/{spec['store_id']}",
            str(spec["store_path"]),
            spec["store_sha256"],
            du_bytes(spec["store_path"]),
            "raw",
            "A0 zarr; store SHA-256 copied from store_manifest.json.",
        )

    if spec["id"] == "deap":
        add(
            "processed",
            "../../DEAP/deap",
            str(spec["store_path"]),
            spec["store_sha256"],
            du_bytes(spec["store_path"]),
            "raw",
            "DEAP float32 cache; aggregate checksum from docs/deap_dataset.json.",
        )

    preprocessed = spec.get("preprocessed")
    if preprocessed:
        for artifact in sorted((root / preprocessed).glob("*/index.parquet")):
            directory = artifact.parent
            add(
                "processed",
                str(directory.relative_to(root)),
                str(directory),
                sha256_file(artifact),
                du_bytes(directory),
                "store",
                "Window indexes, features, masks, and splits; SHA-256 is for index.parquet.",
            )

    runs_dir = root / "runs"
    if not preprocessed and runs_dir.exists():
        for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            metric = run / "metrics.json"
            meta = run / "run.json"
            hash_path = metric if metric.exists() else meta if meta.exists() else None
            add(
                "run",
                f"runs/{run.name}",
                str(run),
                sha256_file(hash_path) if hash_path else "",
                du_bytes(run),
                "run metadata",
                "Run directory; sha256 is for metrics.json when present.",
            )

    for name in ("dataset_description.json", "README.md"):
        p = root / name
        if p.exists():
            add("record", name, str(p), sha256_file(p), p.stat().st_size, "generated", "Dataset record.")

    out = root / "manifest.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset_id",
                "kind",
                "path",
                "target",
                "sha256",
                "bytes",
                "source",
                "license",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_catalog() -> None:
    rows = []
    for spec in DATASETS:
        rows.append(
            {
                "dataset_id": spec["id"],
                "name": spec["name"],
                "task": spec["task"],
                "unit": spec["unit"],
                "n_units": spec["n_units"],
                "channels": spec["channels"],
                "native_sfreq": spec["native_sfreq"],
                "sfreq": spec["sfreq"],
                "window_s": spec["window_s"],
                "step_s": spec["step_s"],
                "split": spec["split"],
                "split_sha256": spec["split_sha256"],
                "store_id": spec["store_id"],
                "store_sha256": spec["store_sha256"],
                "status": spec["status"],
                "license": spec["license"],
                "redistributable": str(spec["redistributable"]).lower(),
                "root": str(spec["root"]),
                "manifest": str(spec["root"] / "manifest.csv"),
            }
        )
    with CATALOG.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ensure_data_links() -> None:
    data = PROJECT / "data"
    for spec in DATASETS:
        link = data / spec["id"]
        ensure_symlink(link, f"../../dataset/{spec['root'].name}")
        ensure_symlink(spec["root"] / "raw", spec["raw_link_target"])
    ensure_symlink(data / "deapdata", "../../dataset/DEAP/data_preprocessed_matlab")
    ensure_symlink(data / "raw", "../../dataset/DEAP/data_original")
    ensure_symlink(data / "processed", "../../dataset/DEAP")
    ensure_symlink(data / "eegmmidb-1.0.0", "../../dataset/_assets/eegmmidb-1.0.0")
    ensure_symlink(data / "pretrained", "../../dataset/_assets/pretrained")


def main() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    for spec in DATASETS:
        spec["root"].mkdir(parents=True, exist_ok=True)
        write_description(spec)
        write_readme(spec)
        write_manifest(spec)
        print(f"wrote {spec['id']}: {spec['root']}")
    write_catalog()
    ensure_data_links()
    print(f"wrote catalog: {CATALOG}")
    print(f"generated: {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
