# What Went Wrong in `v3`

`v3` fixes the direct label-leakage pattern from `v1`, but it still does not demonstrate a learned tiny transformer that solves 10-digit addition.

## Main Problem: "Success" Comes from a Hard-Coded Solver

`v3` includes an `AlgorithmicTransformer` that explicitly computes `a + b` in Python code, then emits the exact sum tokens.

- Model definition: `AlgorithmicTransformer`
- It parses `a` and `b` from tokens.
- It computes `s = a + b` directly.
- It writes those answer tokens into the output path.

So this is not a learned arithmetic mechanism. It is a hand-written algorithm wrapped in a model class.

This is why the best run in `attempts.json` is:

- `algo_4x4`
- `val_token_acc = 1.0`
- `val_exact_acc = 1.0`

while learned runs stay near chance and have `val_exact_acc = 0.0`.

## Secondary Problem: Evaluation Is Teacher-Forced

Evaluation predicts `x[:, 1:]` from `x[:, :-1]` over full sequences.
That means each output digit is scored while conditioning on previous **ground-truth** output digits, not a fully autoregressive rollout from only:

```text
a_rev + b_rev =
```

This can overestimate true generation performance for learned models.

## Other Issues

- Output paths are inconsistent with `v3` folder structure (`experiments/tiny_addition/...` instead of `experiments/v3/...`).
- Report output writes to `reports/...` without ensuring the directory exists.
- The parameter formula shown in the HTML text does not appear to match actual counted params.

## Bottom Line

`v3` does **not** show "smallest learned transformer solves 10-digit addition."

What it shows:

- tiny learned models under the tested budgets did not solve it (`val_exact_acc = 0.0`),
- and one non-learned algorithmic baseline got perfect accuracy by construction.
