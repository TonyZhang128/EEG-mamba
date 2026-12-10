#!/usr/bin/env bash
# Single gate for code, doc integrity and tests.
set -euo pipefail
cd "$(dirname "$0")/.."

uv lock --check
uv run --locked ruff check .
uv run --locked python -m tools.check_docs
uv run --locked python -m tools.check_benchmark_doc
uv run --locked pytest -q
