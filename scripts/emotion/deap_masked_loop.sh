#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$#" -ne 3 ]]; then
  printf 'Usage: bash scripts/emotion/deap_masked_loop.sh WHOLE_TABLES_RUN FROZEN_EEGMAMBA_RUN TRANSFER_PROBE_RUN\n' >&2
  exit 2
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run_and_verify() {
  local stage="$1" report run_dir
  shift
  printf 'Running %s\n' "$stage" >&2
  report="$(uv run --locked python -m "$stage" "$@")"
  read -r run_dir <<< "$report"
  if [[ ! -d "$run_dir" ]]; then
    printf 'No Run directory returned by %s\n' "$stage" >&2
    return 1
  fi
  uv run --locked python -m tools.emotion.deap_diagnostic_run "$run_dir" >&2
  printf '%s\n' "$run_dir"
}

uv run --locked pytest -q tests/tasks/emotion/test_fixed_margin.py tests/tasks/emotion/test_masked_margin.py \
  tests/tasks/emotion/test_ordinal_margin.py tests/tasks/emotion/test_dreamer_locked.py >&2
run_and_verify tools.emotion.deap_masked_margin "$1"
run_and_verify tools.emotion.pair_eegmamba_formal
run_and_verify tools.emotion.calibrate_eegmamba_formal
run_and_verify tools.emotion.simulate_margin_link
run_and_verify tools.emotion.deap_ordinal_margin "$1"
run_and_verify tools.emotion.deap_margin_confidence "$1"
run_and_verify tools.emotion.plan_dreamer_masked_power "$3"
run_and_verify tools.emotion.plan_dreamer_masked_power "$3" --projection
run_and_verify tools.emotion.plan_conditional_partitions "$3"
run_and_verify tools.emotion.deap_fisher_crossfit "$1" "$2"
run_and_verify tools.emotion.conditional_score_geometry "$1" "$2"
