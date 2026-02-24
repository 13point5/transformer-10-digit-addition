# Tiny Transformer 10-Digit Addition Report

## 1) Model architecture

- Layers: 1
- Hidden dimension: 8
- Attention heads: 1
- Feedforward dimension: 1
- Total parameters: 489
- Context length: 19
- Vocabulary size: 20
- Arithmetic base (chunking): 10
- Number of chunks per operand: 10

## 2) Data pipeline

### preprocess(A, B) -> model_input

Given A and B in [0, 10^10 - 1], convert each to base-10 with 10 chunks (least-significant chunk first), then compute chunk sums:

- s_i = chunk_i(A) + chunk_i(B), where s_i in [0, 18]

Then model input prompt tokens are:

- [s0, s1, ..., s_(n-1)]

### Target/output format (autoregressive)

Model generates:

- [t0, t1, ..., t_(n-1)]

where t_i = s_i + carry_i is a packed token in [0, 19]. From each t_i:
- result chunk c_i = t_i mod 10
- next carry carry_{i+1} = floor(t_i / 10)

This keeps carry state explicit while using one token per column, reducing generation length and making exact-match training easier under a strict parameter budget.

### postprocess(model_output) -> C

- Parse generated sequence of packed chunk tokens.
- Reconstruct C by unpacking each t_i into chunk value and carry.
- Return integer C.

Why this format: chunking reduces carry-chain depth while preserving exact arithmetic, and packed outputs keep the task strictly autoregressive with deterministic decoding.

## 3) Training details

- Optimizer: AdamW
- LR schedule: linear warmup + cosine decay
- Batch size: 2048
- Steps completed: 23000
- Approx examples seen: 47104000
- Approx target tokens seen: 471040000
- Curriculum: none
- Total training time (best attempt): 355.7s
- Best validation exact-match: 99.5000% at step 23000

## 4) Training curves

Saved files:

- attempts/h_long_base10_ff1/plots/training_loss_vs_step.svg
- attempts/h_long_base10_ff1/plots/validation_exact_vs_step.svg

## 5) Final evaluation (10,000 held-out)

- Exact-match accuracy: 99.5100%

Failure samples (10):

- A=2249222669, B=5221107094 | pred=7470329753 | target=7470329763
- A=1551574588, B=3883074069 | pred=5434548657 | target=5434648657
- A=4649477889, B=8904575 | pred=4658382454 | target=4658382464
- A=9541419440, B=6879776980 | pred=15421196420 | target=16421196420
- A=451535604, B=8296278949 | pred=8747814543 | target=8747814553
- A=708949939, B=9708334614 | pred=10417284543 | target=10417284553
- A=2683439406, B=3891738169 | pred=6575177565 | target=6575177575
- A=6699019471, B=9747315133 | pred=15446334604 | target=16446334604
- A=7125892809, B=200851757 | pred=7326644566 | target=7326744566
- A=6591968504, B=7876339939 | pred=14468308433 | target=14468308443


## 6) Written log of attempts

See `research_log.md` for chronological notes including each attempt configuration and outcome.

Primary artifact paths:

- Best attempt config: attempts/h_long_base10_ff1/config.json
- Best attempt metrics: attempts/h_long_base10_ff1/result.json
- Failure samples: attempts/h_long_base10_ff1/logs/test_failures_10.json
- Full summary across attempts: summary.json
