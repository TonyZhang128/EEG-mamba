#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$#" -ne 3 ]]; then
  printf 'Usage: bash scripts/emotion/deap_research_loop.sh SPECTRAL_RUN FROZEN_RUN PERIPHERAL_RUN\n' >&2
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

uv run --locked pytest -q tests/tasks/emotion/test_deap_conditional.py tests/tasks/emotion/test_fixed_margin.py >&2
simulation="$(run_and_verify tools.emotion.simulate_fixed_margin)"
whole="$(run_and_verify tools.emotion.deap_fixed_margin "$@")"
site="$(run_and_verify tools.emotion.deap_fixed_margin_sites "$whole")"
training="$(run_and_verify tools.emotion.deap_fixed_margin_training "$whole")"
power="$(run_and_verify tools.emotion.deap_fixed_margin_power "$whole")"
extended="$(run_and_verify tools.emotion.deap_fixed_margin_power "$whole" --extended)"
global="$(run_and_verify tools.emotion.deap_fixed_margin_global "$whole" "$2")"
printf '%s\n' "$simulation" "$whole" "$site" "$training" "$power" "$extended" "$global"
