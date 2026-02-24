# What Went Wrong in `v1` (Why It "Solved" by Hacking)

`v1` reports perfect accuracy, but the setup leaks the answer into the model input.

## Short Version

- Reverse-digit formatting is fine.
- The bug is that `c_rev` (the true sum digits) is already present in the input sequence.
- Training then asks the model to predict those same tokens at the same positions.
- With causal self-attention, each position can still see itself, so copying is enough.

Result: high accuracy does **not** prove the model learned addition.

## Toy Example

Use 2-digit numbers: `23 + 58 = 81`.

Reversed strings:

- `a_rev = "32"`
- `b_rev = "85"`
- `c_rev = "180"` (3 digits for possible carry)

`v1` style token sequence:

```text
<bos> 3 2 + 8 5 = 1 8 0 <eos>
```

In `v1`, `target = ids.clone()`, and loss is applied to the answer region.
So for the answer positions, input token and target token are identical:

```text
input : ... = 1 8 0 <eos>
target: ... = 1 8 0 <eos>
```

The model can output each current token (copy behavior) and get perfect score.

## Why Causal Mask Does Not Save This

The mask blocks only future positions, not the current position.
So answer token at position `t` can attend to token `t` itself, which is already the true answer token.

## Why Reverse Digits Are Not the Problem

Reversing digits is a common, useful trick for arithmetic tasks:

- It makes carry flow left-to-right in generation order.
- That makes the task more causal-friendly for autoregressive models.

So reverse digits are okay; label leakage is the real issue.

## What a Correct Setup Should Do

Use next-token prediction with shifted targets:

```text
x = seq[:-1]
y = seq[1:]
```

And ensure evaluation is generation from a prompt like:

```text
<bos> a_rev + b_rev =
```

without feeding `c_rev` tokens as known input at the same positions being scored.
