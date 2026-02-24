## 2026-02-24 01:40:37
Attempt: `mirror_smoke`
- Params: `489`
- Recur steps: `4`
- d_model/ff_dim: `8/1`
- Best val exact: `0.0000%` @ step `1`
- Test exact (10k): `0.0000%`
- Notes: `exp_revolt489/attempts/mirror_smoke/config.json`
## 2026-02-24 02:00:30
Manual notes for interrupted/failed mirror recurrent runs:

- `mirror_probe_r4` (d=8, ff=1, recur=4):
  - Observed: val exact 0.55% at 2k with high loss; stopped.
  - Interpretation: mirror prompt doubled context length and slowed optimization without immediate exact-match gain.

- `swarm_mr_d8_f1_r3_w2_r0_20260224_014839`:
  - Run was interrupted by debug teardown; partial logs retained.

Summary so far:
- Mirror tokenization is implemented and reproducible, but current hyperparameters underperform baseline packed prompt.
- Needs dedicated schedule tuning and possibly smaller/learned prompt compression.
