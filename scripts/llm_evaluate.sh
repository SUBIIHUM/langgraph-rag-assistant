#!/usr/bin/env bash

set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"
JUDGE_MODEL="${JUDGE_MODEL:-qwen2.5:7b}"
THRESHOLD="${THRESHOLD:-0.7}"

echo "Judge model: $JUDGE_MODEL"
echo "Threshold: $THRESHOLD"

python -m evaluation.run_llm_judge \
  --base-url "$BASE_URL" \
  --ollama-base-url "$OLLAMA_BASE_URL" \
  --judge-model "$JUDGE_MODEL" \
  --threshold "$THRESHOLD" \
  "$@"
