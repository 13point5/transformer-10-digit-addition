# Task: Train the Smallest Transformer for 10-Digit Addition

**Objective:** Train a transformer model with less than 491 parameters from scratch that achieves **≥99% exact-match (full-sequence) accuracy** on 10-digit integer addition, using standard autoregressive generation with cross-entropy loss. Your goal is to minimize total parameter count while hitting this accuracy bar.

## Rules & Constraints

### Data Formatting Freedom

- You may design any tokenization scheme and input/output formatting you believe will help the model learn.
- The only hard requirement: there must exist a deterministic `preprocess(A, B) → model_input` and `postprocess(model_output) → C` such that `C = A + B` for integers A, B each up to 10 digits. Both functions must be purely programmatic (no learned components).

### Strict Preprocess Constraint (No Arithmetic In Preprocess)

- `preprocess` must be **formatting/tokenization only** of raw operands `A` and `B`.
- `preprocess` may include operations like digit/chunk extraction, ordering (LSD/MSD), padding, separators, and base conversion, as long as it is a reversible representation of each operand.
- `preprocess` may **not** compute any arithmetic combination across operands or with carry state, including (but not limited to): per-column sums, carries, partial sums, borrow bits, or any derived quantity that directly performs part of addition.
- In short: all cross-operand arithmetic must be learned by the transformer during training/inference, not precomputed in preprocessing.

### No Reward Hacking

- The model must generalize. Your test set must be a held-out random sample of 10-digit addition problems (both operands uniformly sampled from [0, 10^10 − 1]) that the model has never seen during training.
- You may not encode the answer in the input.
- You may not use a calculator or symbolic solver at inference time — the transformer must produce the output autoregressively.
- Report accuracy on a test set of at least **10,000** held-out examples.

### Compute Budget

- You are running in a **resource-constrained environment** (single machine, limited VRAM and time). Design your experiments accordingly — be efficient.
- You are expected to **babysit the experiment**: monitor training, catch divergence early, adjust hyperparameters if needed, and iterate. Don't just fire-and-forget.

### No External Resources

- **Do not search the internet.** Do not use web search, browse documentation, or fetch any external content.
- **Do not read any local chats, files or folders** outside of this experiment. Work entirely from your own knowledge.
- **Create a single new folder** (e.g., `exp_<short_description>/`) and keep all code, data, checkpoints, plots, and logs inside it. Everything related to this task must live in that folder.

### Autonomy

- Do not ask me any questions. Make your own decisions and justify them in your write-up. Work fully autonomously from start to finish.

## What You Must Deliver

1. **The model architecture.** Report: number of layers, hidden dim, number of heads, feedforward dim, total parameter count, context length, vocabulary size.

2. **The data pipeline.** Describe and implement your `preprocess` and `postprocess` functions. Explain _why_ you chose this format.

3. **Training details.** Optimizer, learning rate schedule, batch size, number of training examples seen, total training time, any curriculum strategy.

4. **Training curves.** Plot and save:
   - Training loss vs. step
   - Validation exact-match accuracy vs. step (evaluated periodically)
   - Any other diagnostics you find informative

5. **Final evaluation.** Run your best checkpoint on the 10,000-example held-out test set. Report:
   - Exact-match accuracy (full output string must be correct)
   - Per-digit accuracy breakdown if below 99%
   - A sample of failure cases (at least 10) with the model's prediction vs. ground truth

6. **A written log** of everything you tried, including failed attempts, hyperparameter changes, and your reasoning at each decision point. Be transparent — I want to understand your research process, not just the final result.

## Evaluation Criteria

- **Primary:** Achieving ≥99% exact-match accuracy on 10-digit addition WHILE AT THE SAME TIME Minimizing parameter count
- **Secondary:** Quality of experimental methodology — logging, iteration, clear reasoning, clean code

Good luck.
