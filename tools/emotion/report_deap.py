"""Aggregate completed DEAP runs by protocol, task, experiment, variant and seed."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from src.tasks.emotion.evaluation.deap_metrics import describe
from src.tasks.emotion.evaluation.deap_plots import plot_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    groups = defaultdict(lambda: defaultdict(dict))
    splits, candidates, data = {}, {}, None
    for path in args.runs:
        summary = json.loads((path / "summary.json").read_text())
        config = json.loads((path / "config.json").read_text())
        if summary["smoke"] != args.smoke or summary["status"] != "completed":
            parser.error(f"Unexpected mode or run status: {path}")
        fingerprint = (
            summary["protocol_version"],
            {name: summary["data_sha256"][name] for name in ("X_eeg.npy", "y.npy")},
            config["channel_names"],
            {k: v for k, v in config["dataset"].items() if k != "cache_dir"},
        )
        if data is None:
            data = fingerprint
        elif data != fingerprint:
            parser.error(f"Different protocol, dataset or preprocessing: {path}")
        protocol, task, seed = (summary[k] for k in ("protocol", "task", "seed"))
        split = splits.setdefault((protocol, task, seed), summary["split_sha256"])
        if split != summary["split_sha256"]:
            parser.error(f"Different test/validation splits for seed {seed}: {path}")
        models = groups[protocol, task]
        group = summary["experiment"], summary["variant"]
        expected = candidates.setdefault(group, config["candidates"])
        if config["candidates"] != expected:
            parser.error(f"Different candidate configurations for {group}: {path}")
        runs = models[group]
        if seed in runs:
            parser.error(f"Duplicate experiment/variant seed: {path}")
        summary["path"] = os.path.relpath(path.resolve(), args.out.resolve())
        runs[seed] = summary

    args.out.mkdir(parents=True, exist_ok=False)
    output = {}
    paired = {}
    lines = ["# DEAP Benchmark", ""]
    if args.smoke:
        lines.extend(["Smoke Test，仅用于验证流程。", ""])
    for (protocol, task), models in sorted(groups.items()):
        section = f"{protocol}_{task}"
        output[section] = {}
        lines += [
            f"## {protocol} · {task}",
            "",
            "| 实验 | Input | Variant | Seeds | Accuracy | Macro-F1 | Runs |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        raw, features, input_types, lstm = {}, {}, {}, {}
        links_by_group = {}
        for (experiment, variant), runs in sorted(models.items()):
            ordered = [runs[seed] for seed in sorted(runs)]
            summary = ordered[0]
            kind = summary["input"]
            key = f"{experiment}/{variant}"
            metrics = describe(
                [{m: d["mean"] for m, d in r["subjects_macro"].items()} for r in ordered]
            )
            output[section][key] = {
                "input": kind,
                "seeds": sorted(runs),
                "metrics": metrics,
                "runs": {r["seed"]: r["run_id"] for r in ordered},
                "seed_metrics": {r["seed"]: r["subjects_macro"] for r in ordered},
            }
            formatted = []
            for metric in ("accuracy", "macro_f1"):
                mean, std = (metrics[metric][k] for k in ("mean", "std"))
                formatted.append(f"{mean:.3f}" if std is None else f"{mean:.3f} ± {std:.3f}")
            links_by_group[key] = {r["seed"]: r["path"] for r in ordered}
            links = " ".join(f"[{r['seed']}]({r['path']}/summary.json)" for r in ordered)
            lines.append(
                f"| {experiment} | {kind} | {variant} | {len(runs)} | "
                f"{formatted[0]} | {formatted[1]} | {links} |"
            )
            scores = [r["subjects_macro"]["macro_f1"]["mean"] for r in ordered]
            label = experiment if variant == "baseline" else f"{experiment}/{variant}"
            (raw if kind == "raw" else features)[label] = scores
            if variant == "baseline" and experiment in (
                "dgcnn_de",
                "dgcnn_psd",
                "dgcnn_de_lds",
                "dgcnn_psd_lds",
            ):
                input_types[kind.upper()] = scores
            if experiment == "lstm":
                lstm[variant] = scores

        comparisons = [
            (("lstm", variant), ("lstm", "baseline"))
            for variant in ("compact", "stable", "regularized")
        ]
        comparisons.extend(
            [
                (("dgcnn_psd", "baseline"), ("dgcnn_de", "baseline")),
                (("dgcnn_psd_lds", "baseline"), ("dgcnn_de_lds", "baseline")),
                (("dgcnn_de_lds", "baseline"), ("dgcnn_de", "baseline")),
            ]
        )
        comparisons.extend(
            ((experiment, "tuned"), (experiment, "baseline"))
            for experiment, variant in models
            if variant == "tuned"
        )
        paired[section] = {}
        for left, right in comparisons:
            common = sorted(models.get(left, {}).keys() & models.get(right, {}).keys())
            if not common:
                continue
            deltas = [
                {
                    key: (
                        models[left][seed]["subjects_macro"][key]["mean"]
                        - models[right][seed]["subjects_macro"][key]["mean"]
                    )
                    if all(
                        models[group][seed]["subjects_macro"][key]["mean"] is not None
                        for group in (left, right)
                    )
                    else None
                    for key in models[left][seed]["subjects_macro"]
                }
                for seed in common
            ]
            name = f"{'/'.join(left)} − {'/'.join(right)}"
            paired[section][name] = {"seeds": common, "metrics": describe(deltas)}
        lines.append("")
        if paired[section]:
            lines.extend(
                [
                    "| 配对对照 | 共同 seeds | Δ Macro-F1 |",
                    "| --- | --- | --- |",
                ]
            )
            for name, comparison in paired[section].items():
                effect = comparison["metrics"]["macro_f1"]
                value = f"{effect['mean']:+.3f}"
                if effect["std"] is not None:
                    value += f" ± {effect['std']:.3f}"
                seeds = ", ".join(map(str, comparison["seeds"]))
                lines.append(f"| {name} | {seeds} | {value} |")
            lines.append("")
        for name, series, title in (
            ("raw_models", raw, "Raw EEG models"),
            ("feature_models", features, "Band-feature models"),
            (
                "input_types",
                {**{k: v for k, v in raw.items() if "/" not in k}, **input_types}
                if input_types
                else {},
                "Raw EEG and DGCNN band features",
            ),
            ("lstm_ablation", lstm, "LSTM ablation"),
        ):
            if series:
                figure = f"{section}_{name}.png"
                plot_comparison(
                    args.out / figure, series, title + (" · Smoke test" if args.smoke else "")
                )
                lines.extend([f"![{title}]({figure})", ""])
        if input_types and raw:
            lines.extend(
                ["Raw EEG 与频带特征组使用不同架构。DE 与 PSD 可通过同一 DGCNN 对照。", ""]
            )
        lines.extend(["### 单次运行图表", ""])
        for key, paths in links_by_group.items():
            links = " ".join(
                f"[{seed}]({path}/figures/learning_curves.png)" for seed, path in paths.items()
            )
            lines.append(f"- {key} 的训练曲线 {links}")
        lines.append("")
    (args.out / "paired_differences.json").write_text(
        json.dumps(paired, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    (args.out / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    (args.out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
