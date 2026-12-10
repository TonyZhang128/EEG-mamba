# Reproduction materials for the anonymous DEAP scoring audit

The aggregate CSVs reproduce the tables and figure without DEAP access. The other commands require separately authorized access to the official DEAP MATLAB files. The package contains no EEG recordings, ratings, participant-level predictions, model weights, or private repository metadata.

## Regenerate the manuscript results

Run from the extracted package root after installing Python 3.10 and uv.

~~~bash
uv sync --locked
uv run --locked python paper/manuscript/build_evidence.py aggregates/aggregation aggregates/fat
~~~

This writes `paper/manuscript/results.tex` and `paper/figures/score_sensitivity.pdf`. The aggregate CSVs contain 144 endpoint scores, 216 paired score contrasts, 24 rank comparisons, and the FAT replay averages. Reversals are determined from unrounded scores. Percentile intervals condition on the original fitted configurations and use participant-cluster draws shared across splits.

## Recompute from authorized data

Apply through the official [DEAP access page](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/download.html). Place the 32 preprocessed MATLAB files in `data/deapdata/`. Follow the provider's terms when handling raw data and predictions.

~~~bash
uv run --locked python -m tools.emotion.prepare_deap
ln -s ../data baseline/data
git -C baseline init -q

(
  cd baseline
  uv sync --locked
  bash scripts/emotion/deap.sh \
    --experiment eegnet tsception acrnn lstm dgcnn_de dgcnn_de_lds dgcnn_psd dgcnn_psd_lds cdcn \
    --protocol subject-dependent subject-independent --task valence arousal \
    --seed 42 43 44 45 46 --device cuda --output-root ../runs/exp-001-v2-cuda
)

uv run --locked python -m tools.emotion.audit_deap_v2
uv run --locked python -m tools.emotion.deap_aggregation_audit
~~~

The `baseline/` directory carries the source and configuration snapshot from the original fixed-configuration runs. The archived source uses a minimal local Git repository to enumerate files for each run snapshot. Git history and commits are unnecessary. The reference outputs used a CUDA server. Retraining can differ across hardware and library backends. With the original archived predictions, the replay is deterministic. The training grid contains 180 runs and writes separate run folders. It is materially larger than the CSV-only replay.

## Published SVM and diagnostic controls

Clone [LibEER](https://github.com/XJTU-EEG/LibEER), [TorchEEG](https://github.com/torcheeg/torcheeg), and the [TSception author implementation](https://github.com/yi-ding-cs/TSception) into local directories of your choosing. Write their checkout paths to the corresponding variables.

| Checkout | Revision |
| --- | --- |
| LibEER | `dddff9776dbdae21195fe320dff0a5ba61628a18` |
| TorchEEG | `4fbe88bd348e4502538f3dac29d108cde6ccb54b` |
| TSception | `9efd666b618d006e32e6da1d30dbc79b1d190604` |

~~~bash
uv run --locked python -m tools.emotion.deap_libeer_parity "$LIBEER"
uv run --locked python -m tools.emotion.deap_libeer_cross "$LIBEER"
PYTHONPATH="$TORCHEEG" uv run --locked --with lmdb==1.7.3 --with xmltodict==0.14.2 \
  python -m tools.emotion.deap_external_controls "$TORCHEEG" "$TSCEPTION"
~~~

The last command uses the reproduced TSception checkpoint from the baseline grid as part of a separate forward-pass check. Randomized-label control results are written to `leakage.csv` under the emitted run directory.

For the FAT pilot, select the same device for both arms. The archived runs used MPS.

~~~bash
uv run --locked python -m tools.emotion.reproduce_fat --protocol repo6_4 --task valence \
  --subjects 0 1 2 3 4 5 6 7 --seed 42 --epochs 200 --device mps \
  --normalize combined --selection test --tag combined
uv run --locked python -m tools.emotion.reproduce_fat --protocol repo6_4 --task valence \
  --subjects 0 1 2 3 4 5 6 7 --seed 42 --epochs 200 --device mps \
  --normalize train --selection last --tag train
uv run --locked python -m tools.emotion.deap_fat_selection_audit "$FAT_COMBINED_RUN" "$FAT_TRAIN_RUN"
~~~

Set the two FAT variables to the emitted run paths. The first command intentionally evaluates the test windows each epoch as a positive control. The reported same-trajectory comparison evaluates the accuracy-selected and final epochs of the combined-normalization run. The train-only arm uses the fixed final epoch.

Third-party license notices accompany the reused code.
