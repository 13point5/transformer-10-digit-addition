# Recurrent and Factorized Sub-491-Parameter Transformers for 10-Digit Addition

**Authors (draft order requested):** Codex Research Agent, 13point5

## Abstract
We study algorithmic generalization for 10-digit integer addition under an extreme parameter budget (<491 parameters). We introduce two compact design ideas for autoregressive addition: (1) factorized carry/digit token channels with recurrent weight sharing, and (2) mirrored prompt tokenization with recurrent weight-tied self-attention. Starting from a 489-parameter packed-target baseline, we reproduce 99.51% exact-match accuracy on a 10,000-example held-out test set. We then build a fully automated swarm search framework that continuously explores recurrent-depth, tokenization, and optimization schedules. Initial ablations show that recurrent tying and token-structure factorization are feasible in-budget, while optimization remains the dominant bottleneck.

## 1. Introduction
The core challenge in tiny arithmetic transformers is long carry propagation under severe capacity constraints. Past small models often learn near-correct digit marginals but fail strict sequence-level exact match.

This work asks: what architectural and tokenization changes provide the best exact-match lift when every parameter counts?

## 2. Setup
- Task: 10-digit integer addition, uniform random operands in [0, 10^10 - 1]
- Objective: autoregressive next-token cross-entropy
- Metric: full-sequence exact match on 10,000 held-out test examples
- Budget: <491 trainable parameters

## 3. Methods
### 3.1 Baseline packed-target representation
- Prompt: per-column sums [s0..s9], LSD-first, each in [0,18]
- Target: packed carry-digit [t0..t9], where ti = si + carry_i in [0,19]
- Deterministic postprocess reconstructs the decimal sum

### 3.2 Factorized-channel recurrent model
- Token semantics split into carry and digit channels
- Separate carry/digit embeddings and output heads
- One materialized transformer block unrolled recurrently (shared weights)
- Parameter count: 487 for d=7, ff=4

### 3.3 Mirror-prompt recurrent model
- Prompt tokenization: [s0..s9, s9..s0]
- Shared recurrent transformer block with tied output embedding
- Parameter count: 489 for d=8, ff=1

### 3.4 Continuous swarm search
A bash-based swarm launches multiple workers indefinitely, each running different schedules and seeds with delay intervals and stop-file control.

## 4. Results (current)
### 4.1 Best completed result
From the baseline packed-target runner:
- 489 parameters
- 99.51% exact-match on 10,000 held-out examples

### 4.2 New architecture status
- Factorized recurrent and mirror recurrent variants are implemented and fully reproducible.
- Best current factorized probe (`recur=1`, 487 params): 59.06% test exact-match (10k held-out).
- Mirror recurrent probes currently underperform baseline and require further schedule tuning.
- Large-scale swarm search is configured to continue exploring these spaces.

## 5. Key Findings
1. Packed carry-digit targets are highly effective under tiny budgets.
2. Weight tying enables deeper computation without parameter growth.
3. Structured token factorization is promising but requires schedule tuning to convert token accuracy into sequence-level exact match.
4. Under this budget, optimization horizon and LR schedule are first-order effects.

## 6. Reproducibility
All code, logs, curves, and swarm scripts are in `exp_revolt489/`.

Primary entrypoints:
- `run_experiment.py` (factorized recurrent)
- `run_mirror_recurrent.py` (mirror recurrent)
- `scripts/swarm_forever.sh` (infinite delayed multi-worker search)
- `scripts/swarm_status.sh` (status and best metrics)

## 7. Ethics and disclosure
This draft is AI-assisted research writing. Final authorship and submission compliance should follow venue policy requirements.
