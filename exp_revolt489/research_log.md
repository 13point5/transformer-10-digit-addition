## 2026-02-24 01:34:15
Attempt: `smoke`
- Params: `487`
- Recurrent steps: `4`
- d_model/ff_dim: `7/4`
- Best val exact: `0.0000%` @ step `1`
- Test exact (10k): `0.0000%`
- Notes: `exp_revolt489/attempts/smoke/config.json`
## 2026-02-24 01:46:09
Attempt: `swarm_fz_d7_f4_r5_w1_r0_20260224_014553`
- Params: `487`
- Recurrent steps: `5`
- d_model/ff_dim: `7/4`
- Best val exact: `0.0000%` @ step `1`
- Test exact (10k): `0.0000%`
- Notes: `exp_revolt489/attempts/swarm_fz_d7_f4_r5_w1_r0_20260224_014553/config.json`
## 2026-02-24 01:56:22
Attempt: `factorized_probe_r1`
- Params: `487`
- Recurrent steps: `1`
- d_model/ff_dim: `7/4`
- Best val exact: `59.0000%` @ step `7500`
- Test exact (10k): `59.0600%`
- Notes: `exp_revolt489/attempts/factorized_probe_r1/config.json`
## 2026-02-24 02:00:00
Manual notes for interrupted/failed factorized recurrent runs:

- `probe_r4_ff4` (d=7, ff=4, recur=4):
  - Observed: val exact stayed 0% through 2k steps; stopped.
  - Interpretation: deep recurrent unroll at this width was hard to optimize.

- `probe_r4_ff4_prog` (progressive curriculum):
  - Observed: still 0% on held-out 10-digit validation during early 3-digit curriculum phase; stopped early.
  - Interpretation: curriculum delayed exposure to full-distribution behavior too much.

- `factorized_long_r5` (d=7, ff=4, recur=5, 32k planned):
  - Observed: ~0.05% val exact at 3k; stopped.
  - Interpretation: larger recurrent depth worsened optimization despite decreasing token loss.

Summary so far:
- Best factorized variant currently is `recur_steps=1` (59.06% test exact at 8k).
- Recurrent depth >1 did not yet translate to higher sequence exact-match under current schedules.
