"""Plot trial metrics and window-level learning curves for the DEAP Benchmark."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def plot_run(out: Path, summary: dict, history: list[dict]) -> None:
    out.mkdir()
    suffix = " · Smoke test" if summary["smoke"] else ""
    cm = np.asarray(summary["pooled_trials"]["confusion"])
    support = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, support, out=np.zeros_like(cm, dtype=float), where=support != 0)
    for name, values, fmt in (("counts", cm, "d"), ("normalized", normalized, ".2f")):
        fig, ax = plt.subplots(figsize=(4.3, 3.6), layout="constrained")
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=max(float(values.max()), 1))
        for (r, c), value in np.ndenumerate(values):
            ax.text(
                c,
                r,
                format(value, fmt),
                ha="center",
                va="center",
                color="white" if value > 0.6 * max(float(values.max()), 1) else "#10243a",
            )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Low", "High"],
            yticks=[0, 1],
            yticklabels=["Low", "High"],
            xlabel="Predicted rating",
            ylabel="True rating",
            title="Trial confusion matrix" + suffix,
        )
        fig.colorbar(image, ax=ax, shrink=0.85)
        save(fig, out / f"confusion_{name}.png")

    subjects = summary["per_subject"]
    for metric, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
        fig, ax = plt.subplots(figsize=(max(5.5, len(subjects) * 0.34), 3.6), layout="constrained")
        ax.bar(list(subjects), [m[metric] for m in subjects.values()], color="#187f85")
        ax.set(
            title=label + " by test subject" + suffix, ylim=(0, 1), ylabel=label, xlabel="Subject"
        )
        ax.tick_params(axis="x", labelrotation=60 if len(subjects) > 12 else 0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        save(fig, out / f"subjects_{metric}.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for candidate in dict.fromkeys(row["candidate"] for row in history):
        rows = [r for r in history if r["candidate"] == candidate]
        epochs = sorted({r["epoch"] for r in rows})
        for axis, key, label in zip(axes, ("loss", "accuracy"), ("Cross-entropy", "Accuracy")):
            for split, line in (("train", "-"), ("validation", "--")):
                avg = [
                    np.mean([r[f"{split}_{key}"] for r in rows if r["epoch"] == ep])
                    for ep in epochs
                ]
                axis.plot(epochs, avg, line, marker=".", label=f"{candidate} · {split}")
            axis.set(xlabel="Epoch", ylabel=label, title=f"Window {label.lower()}")
            axis.grid(alpha=0.2)
    if suffix:
        fig.suptitle("Smoke test")
    axes[0].legend(fontsize=8)
    axes[1].set_ylim(0, 1)
    save(fig, out / "learning_curves.png")


def plot_comparison(path: Path, groups: dict[str, list[float]], title: str) -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(groups) * 0.9), 4.3), layout="constrained")
    for index, values in enumerate(groups.values()):
        error = np.std(values, ddof=1) if len(values) > 1 else 0
        ax.errorbar(index, np.mean(values), yerr=error, fmt="D", capsize=4, color="#10243a")
        jitter = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else [0]
        ax.scatter(index + np.asarray(jitter), values, color="#187f85", alpha=0.65, zorder=3)
    ax.set(
        xticks=range(len(groups)),
        xticklabels=list(groups),
        ylim=(0, 1),
        ylabel="Subject-mean trial Macro-F1",
        title=title,
    )
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=0.2)
    save(fig, path)
