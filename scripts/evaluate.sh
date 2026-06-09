#!/usr/bin/env bash

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

python -m evaluation.run_eval \
  --base-url "$BASE_URL"
