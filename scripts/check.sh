#!/usr/bin/env bash

set -euo pipefail

ruff check app tests
ruff format --check app tests
python -m compileall -q app
pytest -q

echo "All quality checks passed."
