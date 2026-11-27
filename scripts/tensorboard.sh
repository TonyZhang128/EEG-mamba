#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec uv run --locked tensorboard --logdir "${1:-runs}" --port "${2:-6006}"
