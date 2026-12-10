"""Compare crude and sharp log-range bounds using archived masked DEAP tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.utils.env import sha256
from src.tasks.emotion.evaluation.fixed_margin import MarginFiber
from src.tasks.emotion.evaluation.margin_sensitivity import (
    cellwise_oscillation_bound,
    sensitivity_p,
    sharp_cellwise_oscillation,
)
from tools.emotion.deap_diagnostic_run import dump, load, recording, verify
from tools.emotion.deap_fixed_margin_sites import subgroup_indices

OUTPUT = Path("runs/exp-026")
RADII = (0, 0.01, 0.025, 0.05, 0.1)


def run(whole, masked, target):
    panels = load(whole / "splits.json")
    cases = pd.read_csv(masked / "rectangles.csv")
    records = []
    with np.load(whole / "tables.npz") as scores, np.load(masked / "masks.npz") as masks:
        for task in ("valence", "arousal"):
            for block in panels:
                cell = block["cell"]
                key = f"{task}_{cell}"
                y = scores[f"{key}_labels"]
                group = subgroup_indices(block["test_subject"])
                for scenario in cases["mask"].unique():
                    mask = masks[f"{key}_{scenario}"]
                    crude = exact = 0
                    for s in group:
                        local = MarginFiber(y[s], mask[s])
                        crude += cellwise_oscillation_bound(y[s], local.variable_cells(), 1)
                        exact += sharp_cellwise_oscillation(y[s], mask[s])
                    if exact > crude + 1e-6:
                        raise ValueError(f"Unexpected diameter bound for {key}")
                    records.append(
                        {
                            "task": task,
                            "cell": cell,
                            "mask": scenario,
                            "crude": crude,
                            "sharp": exact,
                        }
                    )
    diameters = pd.DataFrame(records)
    diameters.to_csv(target / "diameters.csv", index=False)
    merged = cases.merge(diameters, on=["task", "cell", "mask"], validate="many_to_one")
    output = []
    for key, g in merged.groupby(["task", "mask", "model"], sort=False):
        task, scenario, model = key
        for delta in RADII:
            p = g.p.to_numpy()
            upper = np.minimum(
                1,
                len(p)
                * sensitivity_p(p[:, None], delta * g[["crude", "sharp"]].to_numpy()).min(axis=0),
            )
            output.append(
                {
                    "task": task,
                    "mask": scenario,
                    "model": model,
                    "radius": delta,
                    "crude_p": upper[0],
                    "sharp_p": upper[1],
                }
            )
    pd.DataFrame(output).to_csv(target / "sensitivity.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("whole", type=Path)
    parser.add_argument("masked", type=Path)
    args = parser.parse_args()
    with recording("sharp-sensitivity", {"radii": RADII}, output_root=OUTPUT) as out:
        for p in (args.whole, args.masked):
            verify(p)
        if load(args.masked / "inputs.json").get(args.whole.name) != sha256(
            args.whole / "sha256.json"
        ):
            raise ValueError("Masked run was computed from another archive")
        dump(
            out / "inputs.json",
            {p.name: sha256(p / "sha256.json") for p in (args.whole, args.masked)},
        )
        run(args.whole, args.masked, out)
