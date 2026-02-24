#!/usr/bin/env bash
set -uo pipefail

# Infinite swarm runner for exp_revolt489.
# Stop condition: create file exp_revolt489/STOP_SWARM

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXP_DIR="$ROOT_DIR/exp_revolt489"
LOG_DIR="$EXP_DIR/swarm_logs"
STOP_FILE="$EXP_DIR/STOP_SWARM"

WORKERS="${WORKERS:-3}"
SLEEP_BETWEEN_RUNS="${SLEEP_BETWEEN_RUNS:-20}"
SLEEP_BETWEEN_WORKER_STARTS="${SLEEP_BETWEEN_WORKER_STARTS:-3}"
BASE_STEPS="${BASE_STEPS:-26000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

mkdir -p "$LOG_DIR"

echo "[swarm] root=$ROOT_DIR"
echo "[swarm] workers=$WORKERS sleep_between_runs=$SLEEP_BETWEEN_RUNS"
echo "[swarm] stop by creating $STOP_FILE"

JOB_RUNNER=""
JOB_TAG=""
JOB_CFG=""
JOB_TARGET=""

pick_job() {
  local mode="$1"
  case "$mode" in
    # Factorized recurrent runner configs.
    0)
      JOB_RUNNER="exp_revolt489/run_experiment.py"
      JOB_TAG="fz_d7_f4_r4"
      JOB_CFG="--d-model 7 --ff-dim 4 --recur-steps 4 --lr 0.0040 --warmup-steps 1000 --curriculum none"
      JOB_TARGET="0.996"
      ;;
    1)
      JOB_RUNNER="exp_revolt489/run_experiment.py"
      JOB_TAG="fz_d7_f4_r5"
      JOB_CFG="--d-model 7 --ff-dim 4 --recur-steps 5 --lr 0.0036 --warmup-steps 1400 --curriculum none"
      JOB_TARGET="0.996"
      ;;
    # Mirror recurrent runner configs.
    2)
      JOB_RUNNER="exp_revolt489/run_mirror_recurrent.py"
      JOB_TAG="mr_d8_f1_r3"
      JOB_CFG="--d-model 8 --ff-dim 1 --recur-steps 3 --lr 0.0040 --warmup-steps 1200 --curriculum none"
      JOB_TARGET="0.995"
      ;;
    3)
      JOB_RUNNER="exp_revolt489/run_mirror_recurrent.py"
      JOB_TAG="mr_d8_f1_r4"
      JOB_CFG="--d-model 8 --ff-dim 1 --recur-steps 4 --lr 0.0036 --warmup-steps 1400 --curriculum none"
      JOB_TARGET="0.995"
      ;;
    *)
      JOB_RUNNER="exp_revolt489/run_experiment.py"
      JOB_TAG="fz_d7_f4_r4"
      JOB_CFG="--d-model 7 --ff-dim 4 --recur-steps 4 --lr 0.0040 --warmup-steps 1000 --curriculum none"
      JOB_TARGET="0.996"
      ;;
  esac
}

worker_loop() {
  local wid="$1"
  local round=0

  while true; do
    if [[ -f "$STOP_FILE" ]]; then
      echo "[worker-$wid] stop file detected, exiting"
      break
    fi

    local ts
    ts="$(date +%Y%m%d_%H%M%S)"
    local mode=$(( (round + wid) % 4 ))
    pick_job "$mode"
    local runner="$JOB_RUNNER"
    local model_tag="$JOB_TAG"
    local cfg="$JOB_CFG"
    local target_val="$JOB_TARGET"

    local steps="$BASE_STEPS"
    if (( round % 3 == 2 )); then
      steps=$(( BASE_STEPS + 8000 ))
    fi
    if [[ "$runner" == *"run_mirror_recurrent.py" ]]; then
      steps=$(( steps - 6000 ))
    fi

    local seed=$((1337 + wid * 1000 + round))
    local attempt="swarm_${model_tag}_w${wid}_r${round}_${ts}"
    local log_file="$LOG_DIR/${attempt}.log"

    echo "[worker-$wid] starting $attempt (mode=$mode steps=$steps seed=$seed runner=$runner)"
    if (
      cd "$ROOT_DIR"
      # shellcheck disable=SC2086
      uv run python -u "$runner" \
        --attempt-name "$attempt" \
        --steps "$steps" \
        --batch-size 2048 \
        --eval-interval "$EVAL_INTERVAL" \
        --train-seed "$seed" \
        --val-seed 2027 \
        --test-seed 9091 \
        --min-steps-before-early-stop 10000 \
        --target-val-exact "$target_val" \
        $cfg \
        >"$log_file" 2>&1
    ); then
      echo "[worker-$wid] finished $attempt, sleeping ${SLEEP_BETWEEN_RUNS}s"
    else
      rc=$?
      echo "[worker-$wid] run failed rc=$rc for $attempt (see $log_file), sleeping ${SLEEP_BETWEEN_RUNS}s"
    fi
    round=$(( round + 1 ))
    sleep "$SLEEP_BETWEEN_RUNS"
  done
}

pids=()
for w in $(seq 1 "$WORKERS"); do
  worker_loop "$w" &
  pids+=("$!")
  sleep "$SLEEP_BETWEEN_WORKER_STARTS"
done

echo "[swarm] worker pids: ${pids[*]}"

wait
