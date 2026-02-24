# exp_300carry

300-range parameter experiments for 10-digit addition.

## Main innovation

Carry-only autoregressive output:
- Prompt: per-column sums `[s0..s9]`, each in `[0,18]`
- Model predicts only carry bits `[c1..c10]`
- Digits are reconstructed deterministically from sums + carries in `postprocess`

This shifts the learning target from full digit synthesis to carry dynamics.

## Best result so far

- Attempt: `probe_d6_r1`
- Params: `308`
- Test exact-match (10,000 held-out): `99.71%`
- Carry-sequence exact (10,000 held-out): `99.71%`

## Run

```bash
uv run python -u exp_300carry/run_experiment.py \
  --attempt-name probe_d6_r1 \
  --steps 8000 --eval-interval 500 \
  --batch-size 2048 --lr 0.004 --warmup-steps 500 \
  --d-model 6 --ff-dim 0 --recur-steps 1
```

## Key files

- `run_experiment.py`
- `report.md`
- `research_log.md`
- `summary.json`
