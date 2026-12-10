"""Cross-calibrate held-out archived predictions over two distinct grouping axes."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from src.common.utils.env import sha256
from tools.emotion.deap_aggregation_audit import SUBJECTS, macro_f1, subject_confusion
from tools.emotion.deap_diagnostic_run import dump, recording, references
from tools.emotion.pair_eegmamba_formal import (
    REF,
    SEEDS,
    bootstrap,
    formal_runs,
    index,
    trial_frames,
)

OUTPUT = Path("runs/exp-015")
SEED = 20261218
RIDGE = 0.01
EPS = 1e-6


def calibrator(prob, label):
    x = logit(np.clip(prob, EPS, 1 - EPS))
    design = np.column_stack([x, np.ones_like(x)])
    prior = np.array([1.0, 0.0])

    def loss(weights):
        logits = design @ weights
        residual = weights - prior
        value = np.mean(np.logaddexp(0, logits) - label * logits) + 0.5 * RIDGE * (
            residual @ residual
        )
        gradient = (design.T @ (expit(logits) - label)) / len(label) + RIDGE * residual
        return float(value), gradient

    result = minimize(loss, prior, method="L-BFGS-B", jac=True, bounds=[(0, None), (None, None)])
    if not result.success:
        raise RuntimeError(f"Calibration failed: {result.message}")
    return result.x


def cross_fit(frame, RNG):
    subjects = np.sort(frame.subject.unique())
    videos = np.sort(frame.trial_index.unique())
    left, right = np.array_split(RNG.permutation(subjects), 2)
    first, second = np.array_split(RNG.permutation(videos), 2)
    pairs = product(((left, right), (right, left)), ((first, second), (second, first)))
    score = np.full(len(frame), np.nan)
    prevalence = score.copy()
    coverage = np.zeros(len(frame), dtype=int)
    params = []
    for i, ((tr_s, te_s), (tr_v, te_v)) in enumerate(pairs):
        calibration = frame.subject.isin(tr_s) & frame.trial_index.isin(tr_v)
        testing = frame.subject.isin(te_s) & frame.trial_index.isin(te_v)
        if not calibration.any() or not testing.any():
            raise ValueError("The fixed calibration rectangle is empty")
        alpha, beta = calibrator(frame.prob_high[calibration], frame.label[calibration])
        score[testing] = expit(
            alpha * logit(np.clip(frame.prob_high[testing], EPS, 1 - EPS)) + beta
        )
        prevalence[testing] = (frame.label[calibration].sum() + 0.5) / (calibration.sum() + 1)
        coverage[testing] += 1
        params.append(
            {
                "block": i,
                "alpha": float(alpha),
                "beta": float(beta),
                "calibration_count": int(calibration.sum()),
                "test_count": int(testing.sum()),
                "calibration_subjects": tr_s.tolist(),
                "test_subjects": te_s.tolist(),
                "calibration_videos": tr_v.tolist(),
                "test_videos": te_v.tolist(),
            }
        )
    np.testing.assert_array_equal(coverage, 1)
    return score, prevalence, params


def scores_by_subject(frame, prob):
    y = frame.label.to_numpy()
    logodds = logit(np.clip(prob, EPS, 1 - EPS))
    temp = frame.assign(
        p=prob, brier=(prob - y) ** 2, log_loss=np.logaddexp(0, logodds) - y * logodds
    )
    means = (
        temp.groupby("subject")[["brier", "log_loss"]].mean().reindex(SUBJECTS).fillna(0).to_numpy()
    )
    cm = subject_confusion(frame.assign(prediction=(prob >= 0.5).astype(int)))
    aucs = [
        roc_auc_score(g.label, g.p) for _, g in temp.groupby("subject") if g.label.nunique() == 2
    ]
    return (
        np.column_stack([means, macro_f1(cm)]),
        cm.sum(axis=-1) > 0,
        np.mean(aucs) if aucs else np.nan,
    )


def run(out):
    eeg = index(formal_runs(), lambda s: s["variant"] == "baseline")
    reference = index(references(), lambda s: s["experiment"] == REF[s["protocol"], s["task"]])
    metrics = ("brier", "log_loss", "macro_f1")
    inputs, params, predictions, results, auc_rows = {}, {}, [], [], []
    rng = np.random.default_rng(SEED)
    for k, ((protocol, task), comparator) in enumerate(REF.items()):
        all_scores, active = {}, []
        for seed in SEEDS:
            key = (protocol, task, seed)
            (d1, m1), (d2, m2) = eeg[key], reference[key]
            frames = trial_frames((d1, d2), (m1, m2))
            for name, d, frame in zip(("eegmamba", comparator), (d1, d2), frames, strict=True):
                inputs[d.name] = sha256(d / "trial_predictions.csv")
                calibrated, prevalence, cal = cross_fit(
                    frame, np.random.default_rng(SEED + k * 10 + seed)
                )
                params[d.name] = cal
                predictions.append(
                    frame.assign(
                        protocol=protocol,
                        task=task,
                        seed=seed,
                        model=name,
                        calibrated=calibrated,
                        prevalence=prevalence,
                    )
                )
                for mode, prob in (
                    ("raw", frame.prob_high.to_numpy()),
                    ("cross_calibrated", calibrated),
                    ("prevalence", prevalence),
                ):
                    scores, present, auc = scores_by_subject(frame, prob)
                    all_scores.setdefault((name, mode), []).append(scores)
                    auc_rows.append(
                        {
                            "protocol": protocol,
                            "task": task,
                            "seed": seed,
                            "model": name,
                            "mode": mode,
                            "auc": auc,
                        }
                    )
            active.append(present)
        indicator = np.array(active)
        counts = indicator.sum(axis=1)
        for lhs, rhs in [
            (("eegmamba", "raw"), (comparator, "raw")),
            (("eegmamba", "cross_calibrated"), (comparator, "cross_calibrated")),
            (("eegmamba", "cross_calibrated"), ("eegmamba", "raw")),
            ((comparator, "cross_calibrated"), (comparator, "raw")),
        ]:
            gap = np.asarray(all_scores[lhs]) - np.asarray(all_scores[rhs])
            for i, metric in enumerate(metrics):
                values = gap[..., i]
                samples = bootstrap(values, indicator, rng)
                lo, hi = np.quantile(samples, [0.025, 0.975])
                results.append(
                    {
                        "protocol": protocol,
                        "task": task,
                        "metric": metric,
                        "lhs": "_".join(lhs),
                        "rhs": "_".join(rhs),
                        "delta": np.mean(values.sum(axis=1) / counts),
                        "lo95": lo,
                        "hi95": hi,
                    }
                )
    dump(out / "input_sha256.json", inputs)
    dump(out / "calibration.json", params)
    pd.concat(predictions).to_csv(out / "predictions.csv.gz", index=False)
    pd.DataFrame(auc_rows).to_csv(out / "auc.csv", index=False)
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    with recording(
        "eegmamba-probability", {"seed": SEED, "ridge": RIDGE, "clip": EPS}, output_root=OUTPUT
    ) as dest:
        run(dest)
