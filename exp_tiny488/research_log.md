## 2026-02-24 00:34:05
Attempt: `smoke`
- Device: `cpu`
- Parameter count: `480`
- Steps completed: `20`
- Best val exact: `0.0000%` at step `1`
- Test exact (10k): `0.0000%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/smoke/config.json`
## 2026-02-24 00:39:55
Attempt: `smoke_packed`
- Device: `cpu`
- Parameter count: `480`
- Steps completed: `40`
- Best val exact: `0.0000%` at step `1`
- Test exact (10k): `0.0000%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/smoke_packed/config.json`
## 2026-02-24 00:41:44
Attempt: `b_probe`
- Device: `cpu`
- Parameter count: `480`
- Steps completed: `6000`
- Best val exact: `80.7000%` at step `5250`
- Test exact (10k): `81.5700%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/b_probe/config.json`
## 2026-02-24 00:46:30
Attempt: `smoke_fixedlen`
- Device: `cpu`
- Parameter count: `489`
- Steps completed: `40`
- Best val exact: `0.0000%` at step `1`
- Test exact (10k): `0.0000%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/smoke_fixedlen/config.json`
## 2026-02-24 00:48:43
Attempt: `e_probe_ff1`
- Device: `cpu`
- Parameter count: `489`
- Steps completed: `8000`
- Best val exact: `84.7000%` at step `7500`
- Test exact (10k): `84.0300%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/e_probe_ff1/config.json`
## 2026-02-24 00:52:28
Attempt: `smoke_base10_dynamic`
- Device: `cpu`
- Parameter count: `489`
- Steps completed: `20`
- Best val exact: `0.0000%` at step `1`
- Test exact (10k): `0.0000%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/smoke_base10_dynamic/config.json`
## 2026-02-24 01:00:25
Attempt: `h_long_base10_ff1`
- Device: `cpu`
- Parameter count: `489`
- Steps completed: `23000`
- Best val exact: `99.5000%` at step `23000`
- Test exact (10k): `99.5100%`
- Curriculum: `none`
- Notes: `exp_tiny488/attempts/h_long_base10_ff1/config.json`
## 2026-02-24 01:05:00
Manual experiment notes for runs that were stopped early (included for transparency):

- `a_progressive` (480 params, old carry+digit alternating target, progressive decimal curriculum):
  - Observed behavior: validation exact-match remained at `0.0%` through ~9.5k steps despite loss decreasing.
  - Decision: stop early.
  - Reasoning: model was learning token marginals but not sequence-level correctness under that target format; switched to packed target tokens (one token per column) to reduce autoregressive depth and error compounding.

- `c_probe_3x5` (490 params, base-10 packed format, 3 layers x d=5):
  - Observed behavior: remained at `0.0%` exact through ~2.5k steps, with loss plateau around ~2.18.
  - Decision: stop early.
  - Reasoning: too narrow for this tokenization despite added depth.

- `d_probe_2x6` (486 params, base-10 packed format, 2 layers x d=6):
  - Observed behavior: remained at `0.0%` exact through ~2.25k steps, with similarly high loss.
  - Decision: stop early.
  - Reasoning: reduced width hurt optimization more than depth helped.

- `f_probe_base50_d4` (484 params, base-50 chunking):
  - Observed behavior: exact-match remained near `0.0%`-`0.45%` by ~3.5k steps.
  - Decision: stop early.
  - Reasoning: shorter carry chain was outweighed by harder large-vocabulary token classification under this tiny model.

- `g_probe_base20_d6ff2` (453 params, base-20 chunking):
  - Observed behavior: exact-match stayed around `0.3%`-`1.05%` by ~2.5k steps.
  - Decision: stop early.
  - Reasoning: still much worse than base-10 packed setup.

Consolidated reasoning path:

1. Packed per-column targets outperformed alternating carry/digit format.
2. Width was more critical than depth under the 491-param budget.
3. Base-10 chunking with small vocabulary was easier for this tiny model than larger-base chunk vocabularies.
4. Main bottleneck was optimization horizon; extending schedule (50k planned, early-stopped at 23k) unlocked >99% exact-match.
