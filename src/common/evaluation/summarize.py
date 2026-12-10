"""汇总 runs/ 下的正式运行，并做 LSTM vs Mamba 的配对比较。

用法：
    uv run --locked python -m src.common.evaluation.summarize \
        --runs-root runs --min-subjects 32 --output-json results/baseline_summary.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

METRIC_NAMES = ("macro_f1", "accuracy", "roc_auc")


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_summaries(runs_root: Path, tasks: set[str], min_subjects: int) -> list[dict]:
    summaries = []
    for path in sorted(runs_root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("task") not in tasks:
            continue
        if len(summary.get("subjects", [])) < min_subjects:
            continue
        if len(summary.get("folds", [])) < 5:
            continue
        summary["_path"] = str(path)
        summaries.append(summary)
    return summaries


def _deduplicate_by_seed(summaries: list[dict]) -> list[dict]:
    """Keep the latest run for each (task, model, seed)."""
    latest: dict[tuple[str, str, int], dict] = {}
    for summary in summaries:
        key = (summary["task"], summary["model"], int(summary["seed"]))
        if key not in latest or summary["run_id"] > latest[key]["run_id"]:
            latest[key] = summary
    return list(latest.values())


def _average_over_seeds(summaries: list[dict]) -> tuple[dict[str, dict[str, float]], int]:
    per_subject_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for summary in summaries:
        for subject, metrics in summary["per_subject"].items():
            for name in METRIC_NAMES:
                per_subject_values[subject][name].append(float(metrics[name]))
    per_subject = {
        subject: {name: float(np.nanmean(values[name])) for name in METRIC_NAMES}
        for subject, values in per_subject_values.items()
    }
    return per_subject, len(summaries)


def _describe(per_subject: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    described = {}
    for name in METRIC_NAMES:
        values = np.array([metrics[name] for metrics in per_subject.values()], dtype=float)
        described[name] = {
            "mean": float(np.nanmean(values)),
            "std": float(np.nanstd(values, ddof=1)),
            "n_subjects": int(np.isfinite(values).sum()),
        }
    return described


def _bootstrap_ci(values: np.ndarray, n_boot: int, seed: int = 42) -> list[float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def _holm(pvalues: list[float]) -> list[float]:
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def _paired_comparison(
    per_subject_a: dict[str, dict[str, float]],
    per_subject_b: dict[str, dict[str, float]],
    n_boot: int,
) -> dict:
    subjects = sorted(set(per_subject_a) & set(per_subject_b))
    result = {"n_subjects": len(subjects), "metrics": {}}
    for name in METRIC_NAMES:
        a = np.array([per_subject_a[s][name] for s in subjects], dtype=float)
        b = np.array([per_subject_b[s][name] for s in subjects], dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        diff = b[mask] - a[mask]
        if len(diff) == 0:
            result["metrics"][name] = {
                "diff_mean": float("nan"),
                "ci95": [float("nan"), float("nan")],
                "wilcoxon_p": float("nan"),
            }
            continue
        if np.allclose(diff, 0.0):
            pvalue = 1.0
        else:
            pvalue = float(wilcoxon(diff, alternative="two-sided").pvalue)
        result["metrics"][name] = {
            "diff_mean": float(diff.mean()),
            "ci95": _bootstrap_ci(diff, n_boot),
            "wilcoxon_p": pvalue,
        }
    return result


def summarize(runs_root: Path, tasks: list[str], min_subjects: int, n_boot: int) -> dict:
    summaries = _deduplicate_by_seed(_load_summaries(runs_root, set(tasks), min_subjects))
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for summary in summaries:
        grouped[(summary["task"], summary["model"])].append(summary)

    output: dict = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "runs_root": str(runs_root),
        "min_subjects": min_subjects,
        "tasks": {},
    }

    for task in tasks:
        task_output: dict = {"models": {}, "paired": None}
        per_subject_by_model: dict[str, dict[str, dict[str, float]]] = {}
        for model in ("lstm", "mamba"):
            model_summaries = grouped.get((task, model), [])
            if not model_summaries:
                continue
            per_subject, n_seeds = _average_over_seeds(model_summaries)
            per_subject_by_model[model] = per_subject
            task_output["models"][model] = {
                "n_seeds": n_seeds,
                "run_ids": sorted(s["run_id"] for s in model_summaries),
                "metrics": _describe(per_subject),
            }

        if "lstm" in per_subject_by_model and "mamba" in per_subject_by_model:
            paired = _paired_comparison(
                per_subject_by_model["lstm"],
                per_subject_by_model["mamba"],
                n_boot,
            )
            pvalues = [paired["metrics"][name]["wilcoxon_p"] for name in METRIC_NAMES]
            for name, adjusted in zip(METRIC_NAMES, _holm(pvalues), strict=True):
                paired["metrics"][name]["wilcoxon_p_holm"] = float(adjusted)
            task_output["paired"] = paired

        output["tasks"][task] = task_output
    return output


def _markdown(output: dict) -> str:
    lines = [
        "# DEAP LSTM / Mamba baseline summary",
        "",
        f"- generated_at: {output['generated_at']}",
        f"- runs_root: `{output['runs_root']}`",
        f"- min_subjects: {output['min_subjects']}",
        "",
    ]
    for task, task_output in output["tasks"].items():
        lines.append(f"## {task}")
        lines.append("")
        lines.append("| model | macro-F1 | accuracy | ROC-AUC | subjects | seeds |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for model, model_output in task_output["models"].items():
            metrics = model_output["metrics"]
            lines.append(
                f"| {model} | {metrics['macro_f1']['mean']:.4f} ± "
                f"{metrics['macro_f1']['std']:.4f} | "
                f"{metrics['accuracy']['mean']:.4f} ± {metrics['accuracy']['std']:.4f} | "
                f"{metrics['roc_auc']['mean']:.4f} ± {metrics['roc_auc']['std']:.4f} | "
                f"{metrics['macro_f1']['n_subjects']} | {model_output['n_seeds']} |"
            )
        paired = task_output["paired"]
        if paired:
            lines.append("")
            lines.append("| metric | Mamba − LSTM | 95% CI | Wilcoxon p | Holm p |")
            lines.append("| --- | --- | --- | --- | --- |")
            for name in METRIC_NAMES:
                metric = paired["metrics"][name]
                lines.append(
                    f"| {name} | {metric['diff_mean']:+.4f} | "
                    f"[{metric['ci95'][0]:+.4f}, {metric['ci95'][1]:+.4f}] | "
                    f"{metric['wilcoxon_p']:.4f} | {metric['wilcoxon_p_holm']:.4f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--tasks", type=str, default="valence,arousal")
    parser.add_argument("--min-subjects", type=int, default=32)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--output-json", type=Path, default=Path("results/baseline_summary.json"))
    parser.add_argument("--output-md", type=Path, default=Path("results/baseline_summary.md"))
    args = parser.parse_args()

    output = summarize(args.runs_root, _parse_csv(args.tasks), args.min_subjects, args.n_boot)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.output_md.write_text(_markdown(output) + "\n", encoding="utf-8")
    print(json.dumps(output["tasks"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
