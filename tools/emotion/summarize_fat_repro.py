"""Summarize FAT reproduction runs written by tools.emotion.reproduce_fat."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(metric: dict | None) -> str:
    if not metric or metric.get("mean") is None:
        return "—"
    mean = metric["mean"]
    std = metric.get("std")
    return f"{mean:.4f}" if std is None else f"{mean:.4f} ± {std:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exclude-smoke", action="store_true")
    args = parser.parse_args()
    rows = []
    for path in args.runs:
        if args.exclude_smoke and "smoke" in path.name:
            continue
        summary_path = path / "summary.json"
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        config = json.loads((path / "config.json").read_text())
        if summary.get("status") != "completed":
            continue
        if summary["protocol"] == "pooled10fold":
            trial = summary.get("per_subject", {}).get("trial_macro_f1")
            trial_acc = summary.get("per_subject", {}).get("trial_accuracy")
            units = f"{summary.get('folds')} folds"
        else:
            trial = summary.get("trial_macro_f1")
            trial_acc = summary.get("trial_accuracy")
            units = f"{summary.get('subjects')} subj"
        rows.append(
            {
                "run": path.name,
                "protocol": summary["protocol"],
                "task": summary["task"],
                "units": units,
                "normalize": summary["normalize"],
                "selection": summary["selection"],
                "epochs": summary["epochs"],
                "augment": "yes" if config.get("augment") else "no",
                "mixup": "yes" if config.get("mixup") else "no",
                "window": fmt(summary.get("window_accuracy")),
                "trial_acc": fmt(trial_acc),
                "trial_f1": fmt(trial),
            }
        )
    if not rows:
        raise SystemExit("No completed runs found")
    rows.sort(key=lambda row: (row["protocol"], row["task"], row["normalize"], row["selection"]))
    lines = [
        "| Run | Protocol | Task | Units | Norm | Select | Epochs | Aug | Mixup | Window Acc | Trial Acc | Trial F1 |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| [{row['run']}](../../../runs/exp-003/{row['run']}/) | {row['protocol']} | "
            f"{row['task']} | {row['units']} | {row['normalize']} | {row['selection']} | "
            f"{row['epochs']} | {row['augment']} | {row['mixup']} | {row['window']} | "
            f"{row['trial_acc']} | {row['trial_f1']} |"
        )
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
