"""Fetch only small public BIDS metadata files for independent-cohort planning."""

from pathlib import Path
from urllib.request import Request, urlopen

from src.common.utils.env import sha256
from tools.emotion.deap_diagnostic_run import dump, recording

OUTPUT = Path("runs/exp-030")
MAX_BYTES = 96 * 1024
BASES = {
    "faced": "https://data.nemar.org/nm000112/v1.1.4/",
    "dens": "https://data.nemar.org/on003751/v1.0.0/",
}
PATHS = {
    "faced": {
        "structure": "?format=json",
        "description": "dataset_description.json",
        "events_schema": "sub-000/eeg/sub-000_task-watchingVideoClips_events.json",
        "eeg_schema": "sub-000/eeg/sub-000_task-watchingVideoClips_eeg.json",
        "stimuli_schema": "stimuli/stimuli.json",
    },
    "dens": {
        "structure": "?format=json",
        "description": "dataset_description.json",
        "beh_listing": "sub-mit003/beh/?format=json",
        "eeg_listing": "sub-mit003/eeg/?format=json",
    },
}


def fetch(url):
    with urlopen(
        Request(url, headers={"User-Agent": "EEG-Research metadata audit"}), timeout=12
    ) as resp:
        if not resp.geturl().startswith("https://data.nemar.org/"):
            raise OSError("Metadata fetch redirected outside the approved public host")
        length = resp.headers.get("Content-Length")
        if length is not None and int(length) > MAX_BYTES:
            raise OSError("Metadata file above study limit")
        raw = resp.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise OSError("Metadata file above study limit")
    return raw


def main(out):
    import json

    summary, manifests = {}, []
    for name, details in PATHS.items():
        values = {}
        for kind, relative in details.items():
            url = BASES[name] + relative
            raw = fetch(url)
            parsed = json.loads(raw)
            file = out / f"{name}_{kind}.json"
            file.write_bytes(raw)
            manifests.append(
                {"url": url, "file": file.name, "sha256": sha256(file), "bytes": len(raw)}
            )
            values[kind] = parsed
        summary[name] = {
            "snapshot_subject_directories": sum(
                f["kind"] == "dir" and f["name"].startswith("sub-")
                for f in values["structure"]["children"]
            ),
            "license": values["description"]["License"],
            "dataset_doi": values["description"].get("DatasetDOI"),
        }
        for kind, parsed in values.items():
            if kind.endswith("_schema"):
                summary[name][kind + "_keys"] = list(parsed)
            if kind.endswith("_listing"):
                summary[name][kind + "_files"] = [f["name"] for f in parsed["children"]]
    dump(out / "summary.json", summary)
    dump(out / "metadata_sources.json", manifests)


if __name__ == "__main__":
    with recording(
        "external-design-metadata",
        {"snapshot": BASES, "max_bytes_per_file": MAX_BYTES},
        output_root=OUTPUT,
    ) as out:
        main(out)
