"""CPU inference only. Replay archived EEGNet and measure eight-trial validation uncertainty."""

import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from braindecode.models import EEGNet

from src.common.utils.env import sha256
from src.tasks.emotion.dataset.deap import load_deap_cache
from src.tasks.emotion.models.deap_baselines import build_baseline
from src.tasks.emotion.training.deap_classical import macro
from tools.emotion.deap_diagnostic_data import frames
from tools.emotion.deap_diagnostic_run import indices, load, recording, references


def functional_eegnet(x, state):
    def norm(t, key):
        return F.batch_norm(
            t,
            state[key + ".running_mean"],
            state[key + ".running_var"],
            state[key + ".weight"],
            state[key + ".bias"],
            training=False,
            eps=0.001,
        )

    x = F.conv2d(x[:, None], state["conv_temporal.weight"], padding=(0, 32))
    x = norm(x, "bnorm_temporal")
    w = state["conv_spatial.parametrizations.weight.original"].renorm(2, 0, 1)
    x = F.conv2d(x, w, groups=8)
    x = F.avg_pool2d(F.elu(norm(x, "bnorm_1")), (1, 4))
    x = F.conv2d(x, state["conv_separable_depth.weight"], padding=(0, 8), groups=16)
    x = F.conv2d(x, state["conv_separable_point.weight"])
    x = F.avg_pool2d(F.elu(norm(x, "bnorm_2")), (1, 8))
    return F.conv2d(
        x, state["final_layer.conv_classifier.weight"], state["final_layer.conv_classifier.bias"]
    ).flatten(1)


def main(out):
    cache = load_deap_cache()
    summary, selection = [], []
    rng = np.random.default_rng(42)
    for d, s in references():
        if (s["protocol"], s["task"], s["experiment"]) == ("subject-dependent", "valence", "lstm"):
            h = pd.read_csv(d / "history.csv")
            for unit, g in h.groupby("unit"):
                chosen = load(d / unit / "selection.json")["candidates"]["baseline"]
                selection.append(
                    {
                        "run": d.name,
                        "subject": unit,
                        "epoch": chosen["epoch"],
                        "tied_epochs": int(
                            np.isclose(g.validation_trial_macro_f1, chosen["trial_macro_f1"]).sum()
                        ),
                        "train_first": g.train_loss.iloc[0],
                        "train_last": g.train_loss.iloc[-1],
                        "val_first": g.validation_loss.iloc[0],
                        "val_last": g.validation_loss.iloc[-1],
                    }
                )
        if s["seed"] != 42 or s["experiment"] not in ("eegnet", "lstm"):
            continue
        if s["experiment"] == "lstm" and (s["protocol"], s["task"]) != (
            "subject-dependent",
            "valence",
        ):
            continue
        cfg = load(d / "config.json")
        archived = pd.read_csv(d / "window_predictions.csv").set_index(
            ["subject", "trial_index", "window_index"]
        )
        splits = load(d / "splits.json")
        dest = out / d.name
        dest.mkdir()
        shutil.copyfile(d / "splits.json", dest / "splits.json")
        for unit, rows in list(splits.items())[:4]:
            params = cfg["candidates"]["baseline"]["params"]
            is_eeg = s["experiment"] == "eegnet"
            model = (
                EEGNet(n_chans=32, n_outputs=2, n_times=128, sfreq=128, **params)
                if is_eeg
                else build_baseline("lstm", "raw", (32, 128), 128, cfg["channel_names"], params)
            )
            state = torch.load(d / unit / "model.pt", map_location="cpu", weights_only=True)[
                "model_state_dict"
            ]
            model.load_state_dict(state)
            model.eval()
            stats = np.load(d / unit / "standardizer.npz")
            target = dest / unit
            target.mkdir()
            for part in ["test"] if is_eeg else ["test", "validation"]:
                sample = rows[part][:8]
                xs = []
                for i, t in indices(sample):
                    raw = cache.x[i, t].reshape(32, 63, 128)
                    corrected = (raw[:, 3:] - raw[:, :3].mean(1, keepdims=True)).transpose(1, 0, 2)
                    xs.append((corrected - stats["mean"]) / stats["std"])
                x = torch.from_numpy(np.concatenate(xs))
                with torch.no_grad():
                    logits = torch.cat([model(batch) for batch in x.split(64)])
                    if is_eeg:
                        other = torch.cat(
                            [functional_eegnet(batch, state) for batch in x.split(64)]
                        )
                        max_logit_diff = (logits - other).abs().max().item()
                        torch.testing.assert_close(logits, other, atol=1e-5, rtol=1e-5)
                p = logits.softmax(1)[:, 1].numpy().astype(float).reshape(-1, 60)
                w, t = frames(sample, p, s["experiment"])
                w.to_csv(target / (part + "_windows.csv.gz"), index=False)
                t.to_csv(target / (part + "_trials.csv"), index=False)
                row = {
                    "run": d.name,
                    "unit": unit,
                    "part": part,
                    "n_windows": len(w),
                    "model_sha256": sha256(d / unit / "model.pt"),
                }
                if is_eeg:
                    row["functional_logit_max_abs"] = max_logit_diff
                if part == "test":
                    old = archived.loc[
                        pd.MultiIndex.from_frame(w[["subject", "trial_index", "window_index"]])
                    ].prob_high
                    row["cuda_cpu_max_abs"] = np.max(np.abs(old.to_numpy() - p.ravel()))
                    row["decision_mismatch"] = int(
                        np.sum((old.to_numpy() >= 0.5) != (p.ravel() >= 0.5))
                    )
                    row["passes_original_tolerance"] = bool(row["cuda_cpu_max_abs"] <= 0.0002)
                    before = old.to_numpy().reshape(-1, 60).mean(1)
                    row["trial_decision_mismatch"] = int(
                        np.sum((before >= 0.5) != (p.mean(1) >= 0.5))
                    )
                else:
                    y = t.label.to_numpy()
                    pred = t.prediction.to_numpy()
                    ids = rng.integers(0, len(y), size=(2000, len(y)))
                    boot = np.array([macro(y[a], pred[a]) for a in ids])
                    row.update(
                        validation_f1=macro(y, pred),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        bootstrap_sd=boot.std(ddof=1),
                    )
                summary.append(row)
    pd.DataFrame(summary).to_csv(out / "replay.csv", index=False)
    pd.DataFrame(selection).to_csv(out / "checkpoint_selection.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with recording(
        "checkpoints",
        {
            "seed": 42,
            "bootstrap": 2000,
            "device": "cpu",
            "train": False,
            "archive_probability_tolerance": 0.0002,
        },
    ) as out:
        main(out)
