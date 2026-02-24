# exp_revolt489

Second-generation research workspace exploring new tokenizations and architectures under the strict `<491` parameter budget.

## What is inside
- `run_experiment.py`: factorized carry/digit channel model with recurrent weight-tied block (`487` params with default settings).
- `run_mirror_recurrent.py`: mirrored prompt tokenization + recurrent weight-tied transformer (`489` params with default settings).
- `scripts/swarm_forever.sh`: delayed multi-worker infinite search loop.
- `scripts/swarm_status.sh`: quick status + best-result summary.
- `arxiv_draft.md`: paper draft scaffold.

## Run one factorized attempt
```bash
uv run python -u exp_revolt489/run_experiment.py \
  --attempt-name factorized_trial \
  --steps 8000 --eval-interval 500 \
  --d-model 7 --ff-dim 4 --recur-steps 1
```

## Run one mirror attempt
```bash
uv run python -u exp_revolt489/run_mirror_recurrent.py \
  --attempt-name mirror_trial \
  --steps 8000 --eval-interval 500 \
  --d-model 8 --ff-dim 1 --recur-steps 4
```

## Run infinite swarm search
```bash
WORKERS=2 BASE_STEPS=26000 bash exp_revolt489/scripts/swarm_forever.sh
```

Stop swarm safely:
```bash
touch exp_revolt489/STOP_SWARM
```

Check status:
```bash
bash exp_revolt489/scripts/swarm_status.sh
```

## Current status
- Best from this folder so far: `factorized_probe_r1` at `59.06%` test exact.
- Previous generation best (in `exp_tiny488`): `99.51%` test exact at 489 params.
