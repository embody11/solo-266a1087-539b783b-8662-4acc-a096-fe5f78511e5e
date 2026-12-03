#!/usr/bin/env bash
# Demo requests against a running service (default: http://127.0.0.1:8000).
#
#   scripts/demo_requests.sh [base_url]
#
# Shows: health probe, /v1/models weight-table summaries, speculative
# completion and the greedy reference completion on the same prompt.
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"

echo "== GET /health =="
curl -fsS "${BASE_URL}/health"; echo

echo
echo "== GET /v1/models (table summaries incl. shape and SHA-256) =="
curl -fsS "${BASE_URL}/v1/models"; echo

echo
echo "== POST /v1/speculative-decode (prompt [0], gamma=4, cap 32) =="
curl -fsS -X POST "${BASE_URL}/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32,"max_positions_per_round":4}'; echo

echo
echo "== POST /v1/greedy-decode (same prompt; output must match token for token) =="
curl -fsS -X POST "${BASE_URL}/v1/greedy-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32}'; echo
