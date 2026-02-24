# Carry-Only 300-Range Tiny Transformer Report

## Best attempt

- Attempt: `probe_d6_r1`
- Parameter count: `308`
- Test exact-match on 10,000 held-out: `99.7100%`
- Test carry-sequence exact on 10,000 held-out: `99.7100%`

## Architecture

- Type: `carry_only_recurrent_transformer`
- Materialized layers: `1`
- Recurrent unroll steps: `1`
- Hidden dim: `6`
- Heads: `1`
- FF dim: `0`
- Context length: `19`
- Vocab size: `19`

## Tokenization Innovation

- Prompt tokens: column sums `[s0..s9]`.
- Model outputs only carry bits `[c1..c10]` autoregressively.
- Decimal digits are reconstructed deterministically from prompt sums and predicted carries.

This shifts learning burden from full digit generation to carry dynamics.

## Curves

- `attempts/probe_d6_r1/plots/training_loss_vs_step.svg`
- `attempts/probe_d6_r1/plots/validation_exact_vs_step.svg`
- `attempts/probe_d6_r1/plots/validation_carry_exact_vs_step.svg`

## Failure samples (10)

- A=1308973908, B=237166791 | pred=1546140709 | target=1546140699
- A=1942292993, B=123328236 | pred=2065621239 | target=2065621229
- A=1242330937, B=946799482 | pred=2189130429 | target=2189130419
- A=637031503, B=1324271686 | pred=1961303199 | target=1961303189
- A=751446657, B=1674304912 | pred=2425751579 | target=2425751569
- A=692233049, B=1902526520 | pred=2594759579 | target=2594759569
- A=1207938254, B=141608725 | pred=1349546989 | target=1349546979
- A=1559903019, B=319253290 | pred=1879156319 | target=1879156309
- A=1454340309, B=375591570 | pred=1829931889 | target=1829931879
- A=517084691, B=1792570718 | pred=2309655419 | target=2309655409

## Logs

- `research_log.md`
- `summary.json`
