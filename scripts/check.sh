#!/usr/bin/env bash
# Single gate for code, doc integrity and tests.
set -euo pipefail
cd "$(dirname "$0")/.."

uv lock --check
uv run --locked ruff check .
uv run --locked python tools/check_docs.py
uv run --locked python tools/check_benchmark_doc.py
uv run --locked pytest -q
