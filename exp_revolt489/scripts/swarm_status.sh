#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="$ROOT_DIR/exp_revolt489/swarm_logs"

if [[ ! -d "$LOG_DIR" ]]; then
  echo "no swarm logs yet"
  exit 0
fi

echo "=== latest logs ==="
ls -1t "$LOG_DIR" | head -n 10

echo
echo "=== running training processes ==="
pgrep -af "exp_revolt489/run_experiment.py" || true
pgrep -af "exp_revolt489/run_mirror_recurrent.py" || true

echo
echo "=== best result so far ==="
if [[ -f "$ROOT_DIR/exp_revolt489/summary.json" ]]; then
  jq '.attempts | max_by(.test.exact_match) | {attempt_name, params: .param_count, val_best: .training.best_val_exact, test_exact: .test.exact_match}' "$ROOT_DIR/exp_revolt489/summary.json"
else
  echo "summary.json not found (factorized runner)"
fi

if [[ -f "$ROOT_DIR/exp_revolt489/summary_mirror.json" ]]; then
  jq '.attempts | max_by(.test.exact_match) | {attempt_name, params: .param_count, val_best: .training.best_val_exact, test_exact: .test.exact_match}' "$ROOT_DIR/exp_revolt489/summary_mirror.json"
else
  echo "summary_mirror.json not found (mirror runner)"
fi
