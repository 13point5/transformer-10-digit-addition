# Recurrent Factorized Tiny Transformer Report

## Best attempt

- Attempt: `factorized_probe_r1`
- Parameter count: `487`
- Test exact-match on 10,000 held-out: `59.0600%`

## Architecture

- Type: `recurrent_weight_tied_factorized_transformer`
- Materialized layers: `1`
- Recurrent unroll steps: `1`
- Hidden dim: `7`
- Heads: `1`
- FF dim: `4`
- Context length: `19`
- Vocab size: `20`

## Tokenization (innovation)

- Prompt tokens: column sums `[s0..s9]`, each in `[0,18]`.
- Target tokens: packed `[t0..t9]`, each `t = 10*carry + digit` in `[0,19]`.
- Model embedding/output are factorized into two channels:
  - `carry` channel with 2 classes
  - `digit` channel with 10 classes

This converts a flat 20-way token problem into structured dual-head prediction with shared latent state.

## Training details

- Optimizer: `AdamW`
- LR schedule: `linear_warmup_cosine_decay`
- Max LR: `0.004`
- Warmup steps: `500`
- Batch size: `2048`
- Steps completed: `8000`
- Examples seen (approx): `16384000`
- Training time: `156.3s`
- Best validation exact: `59.0000%`

## Curves

- `attempts/factorized_probe_r1/plots/training_loss_vs_step.svg`
- `attempts/factorized_probe_r1/plots/validation_exact_vs_step.svg`

## Failure samples (10)

- A=4799442509, B=5894137703 | pred=10683580212 | target=10693580212
- A=142920145, B=6786733509 | pred=6828653654 | target=6929653654
- A=319594069, B=6561375753 | pred=6880869822 | target=6880969822
- A=5493995360, B=8523283731 | pred=14017278091 | target=14017279091
- A=3480514002, B=8212579024 | pred=11693083026 | target=11693093026
- A=2117864753, B=715494767 | pred=2833358520 | target=2833359520
- A=9876409264, B=6915733207 | pred=16782142471 | target=16792142471
- A=5082518491, B=8136738403 | pred=13218256894 | target=13219256894
- A=4458510639, B=9430908276 | pred=13888418815 | target=13889418915
- A=394288618, B=5300808540 | pred=5695087159 | target=5695097158

## Logs

- `research_log.md`
- `summary.json`
