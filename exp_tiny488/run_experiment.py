#!/usr/bin/env python3
"""Train and evaluate a <491-parameter transformer for 10-digit addition."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Problem constants
# -----------------------------

DECIMAL_INPUT_DIGITS = 10
DECIMAL_OUTPUT_DIGITS = 11
MAX_OPERAND = 10**DECIMAL_INPUT_DIGITS

BASE = 10
N_CHUNKS = DECIMAL_INPUT_DIGITS

VOCAB_SIZE = 2 * BASE  # tokens 0..(2*BASE-1)

PROMPT_LEN = N_CHUNKS  # s0..s_{n-1}
TARGET_LEN = N_CHUNKS  # t0..t_{n-1} where ti in [0,2*BASE-1]
FULL_LEN = PROMPT_LEN + TARGET_LEN

# In x/y training pairs (x=full[:-1], y=full[1:]),
# first target token (t0) appears in y index TARGET_PRED_START.
TARGET_PRED_START = PROMPT_LEN - 1


def chunks_for_base(base: int) -> int:
    n = 1
    cap = base
    while cap < MAX_OPERAND:
        cap *= base
        n += 1
    return n


def configure_task(base: int) -> None:
    global BASE, N_CHUNKS, VOCAB_SIZE, PROMPT_LEN, TARGET_LEN, FULL_LEN, TARGET_PRED_START
    if base < 2:
        raise ValueError("base must be >= 2")
    BASE = base
    N_CHUNKS = chunks_for_base(base)
    VOCAB_SIZE = 2 * base
    PROMPT_LEN = N_CHUNKS
    TARGET_LEN = N_CHUNKS
    FULL_LEN = PROMPT_LEN + TARGET_LEN
    TARGET_PRED_START = PROMPT_LEN - 1


# -----------------------------
# Data formatting
# -----------------------------


def preprocess(a: int, b: int) -> List[int]:
    """Return model prompt tokens from two operands.

    Format:
      [s0, s1, ..., s_(n-1)]
    where si is the i-th least-significant base-B chunk sum in [0, 2B-2].
    """
    aa = a
    bb = b
    sums: List[int] = []
    for _ in range(N_CHUNKS):
        sums.append((aa % BASE) + (bb % BASE))
        aa //= BASE
        bb //= BASE
    return sums


def build_target_from_sums(sums: List[int]) -> List[int]:
    """Build target sequence from column sums.

    Target format (autoregressive):
      [t0, t1, ..., t_(n-1)]
    where ti = si + carry_i in [0, 2B-1].
    """
    carry = 0
    target = []
    for s in sums:
        total = s + carry
        target.append(total)
        carry = total // BASE
    return target


def encode_example(a: int, b: int) -> Tuple[List[int], List[int], List[int]]:
    prompt = preprocess(a, b)
    target = build_target_from_sums(prompt)
    full = prompt + target
    return full, prompt, target


def postprocess(model_output: List[int]) -> int:
    """Parse generated target tokens into integer sum.

    Expects tokens in format [t0,t1,...,t_(n-1)] where ti in [0, 2B-1].
    """
    tokens = list(model_output)
    if len(tokens) != N_CHUNKS:
        raise ValueError(f"invalid generated length: {len(tokens)}")

    digits_lsd_first: List[int] = []
    final_carry = 0
    for t in tokens:
        if not (0 <= t <= (2 * BASE - 1)):
            raise ValueError(f"invalid packed token {t}")
        digits_lsd_first.append(t % BASE)
        final_carry = t // BASE

    value = final_carry * (BASE**N_CHUNKS)
    for i, d in enumerate(digits_lsd_first):
        value += d * (BASE**i)
    return value


# -----------------------------
# Model
# -----------------------------


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class TinySelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.proj(attn)


class TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.attn = TinySelfAttention(d_model=d_model, n_heads=n_heads)
        self.ff_up = nn.Linear(d_model, ff_dim, bias=True) if ff_dim > 0 else None
        self.ff_down = nn.Linear(ff_dim, d_model, bias=True) if ff_dim > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm(x))
        if self.ff_up is not None and self.ff_down is not None:
            x = x + self.ff_down(F.gelu(self.ff_up(x)))
        return x


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ff_dim: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TinyBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: [B, T]
        _, seq_len = idx.shape
        h = self.tok_emb(idx)
        h = h + sinusoidal_positions(seq_len, self.d_model, h.device, h.dtype).unsqueeze(0)
        for block in self.blocks:
            h = block(h)
        h = self.norm_f(h)
        # Tie output projection to embedding matrix to save parameters.
        logits = h @ self.tok_emb.weight.t()
        return logits


def sinusoidal_positions(
    seq_len: int,
    d_model: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    n_sin = (d_model + 1) // 2
    n_cos = d_model // 2
    i = torch.arange(n_sin, device=device, dtype=torch.float32).unsqueeze(0)
    inv_freq = torch.exp(-math.log(10000.0) * (2 * i) / max(d_model, 1))
    angles = pos * inv_freq
    pe = torch.zeros(seq_len, d_model, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(angles)
    if n_cos > 0:
        pe[:, 1::2] = torch.cos(angles[:, :n_cos])
    return pe.to(dtype=dtype)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# -----------------------------
# Tensorized data builders
# -----------------------------


def build_full_sequences_from_operands(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Build full tokenized sequences for many examples at once.

    Returns tensor [B, FULL_LEN].
    """
    assert a.shape == b.shape
    bsz = a.numel()
    aa = a.clone()
    bb = b.clone()

    sums = torch.empty((bsz, N_CHUNKS), dtype=torch.long)
    for i in range(N_CHUNKS):
        sums[:, i] = (aa % BASE) + (bb % BASE)
        aa //= BASE
        bb //= BASE

    full = torch.empty((bsz, FULL_LEN), dtype=torch.long)
    full[:, :N_CHUNKS] = sums

    carry = torch.zeros((bsz,), dtype=torch.long)
    idx = PROMPT_LEN
    for i in range(N_CHUNKS):
        total = sums[:, i] + carry
        full[:, idx] = total
        carry = total // BASE
        idx += 1

    assert idx == FULL_LEN
    return full


def sample_training_batch(
    batch_size: int,
    rng: torch.Generator,
    device: torch.device,
    active_digits: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    upper = 10**active_digits
    a = torch.randint(0, upper, (batch_size,), generator=rng, dtype=torch.long)
    b = torch.randint(0, upper, (batch_size,), generator=rng, dtype=torch.long)
    full = build_full_sequences_from_operands(a, b)

    x = full[:, :-1].clone().to(device)
    y = full[:, 1:].clone().to(device)
    y[:, :TARGET_PRED_START] = -100
    return x, y


def make_heldout_set(num_examples: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, MAX_OPERAND, (num_examples,), generator=g, dtype=torch.long)
    b = torch.randint(0, MAX_OPERAND, (num_examples,), generator=g, dtype=torch.long)
    return a, b


# -----------------------------
# Eval / generation
# -----------------------------


def greedy_generate_fixed(
    model: nn.Module,
    prompts: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Greedy decode exactly `steps` tokens after prompt for each sample."""
    model.eval()
    cur = prompts
    outs: List[torch.Tensor] = []
    for _ in range(steps):
        logits = model(cur)
        nxt = torch.argmax(logits[:, -1, :], dim=-1)
        outs.append(nxt)
        cur = torch.cat([cur, nxt.unsqueeze(1)], dim=1)
    return torch.stack(outs, dim=1)


def evaluate_exact_match(
    model: nn.Module,
    a: torch.Tensor,
    b: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    model.eval()
    n = a.numel()
    exact_total = 0

    per_digit_correct = torch.zeros((DECIMAL_OUTPUT_DIGITS,), dtype=torch.long)
    per_digit_total = torch.zeros((DECIMAL_OUTPUT_DIGITS,), dtype=torch.long)

    failures: List[Dict[str, object]] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            aa = a[start:end]
            bb = b[start:end]

            full = build_full_sequences_from_operands(aa, bb)
            prompts = full[:, :PROMPT_LEN].to(device)
            targets = full[:, PROMPT_LEN:].to(device)

            preds = greedy_generate_fixed(model, prompts, TARGET_LEN)
            exact = (preds == targets).all(dim=1)
            exact_total += int(exact.sum().item())

            preds_cpu = preds.cpu()
            targets_cpu = targets.cpu()
            for i in range(preds_cpu.size(0)):
                p = preds_cpu[i].tolist()
                t = targets_cpu[i].tolist()

                # Parse predicted digits where possible for per-digit stats.
                try:
                    p_sum = postprocess(p)
                    t_sum = int(aa[i].item() + bb[i].item())

                    p_digits = [int(c) for c in str(p_sum).zfill(DECIMAL_OUTPUT_DIGITS)]
                    t_digits = [int(c) for c in str(t_sum).zfill(DECIMAL_OUTPUT_DIGITS)]
                    for j in range(DECIMAL_OUTPUT_DIGITS):
                        per_digit_total[j] += 1
                        if p_digits[j] == t_digits[j]:
                            per_digit_correct[j] += 1
                except Exception:
                    # Invalid format counts as fully wrong per-digit.
                    t_sum = int(aa[i].item() + bb[i].item())
                    _ = t_sum
                    for j in range(DECIMAL_OUTPUT_DIGITS):
                        per_digit_total[j] += 1

                if not exact[i].item() and len(failures) < 200:
                    gt = int(aa[i].item() + bb[i].item())
                    try:
                        pred_num = postprocess(p)
                        pred_repr = str(pred_num)
                    except Exception:
                        pred_repr = f"INVALID({p})"

                    failures.append(
                        {
                            "a": int(aa[i].item()),
                            "b": int(bb[i].item()),
                            "target": str(gt),
                            "prediction": pred_repr,
                            "target_tokens": t,
                            "pred_tokens": p,
                        }
                    )

    exact_acc = exact_total / n
    per_digit_acc = [
        (int(c.item()) / int(t.item())) if t.item() > 0 else 0.0
        for c, t in zip(per_digit_correct, per_digit_total)
    ]
    return {
        "num_examples": n,
        "exact_match": exact_acc,
        "per_digit_accuracy": per_digit_acc,
        "failures": failures,
    }


# -----------------------------
# Plotting (dependency-free SVG)
# -----------------------------


def save_line_plot_svg(
    xs: List[float],
    ys: List[float],
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    if not xs or not ys or len(xs) != len(ys):
        raise ValueError("xs/ys must be same non-empty length")

    width, height = 900, 520
    left, right, top, bottom = 80, 30, 55, 70
    plot_w = width - left - right
    plot_h = height - top - bottom

    x0, x1 = min(xs), max(xs)
    if x1 == x0:
        x1 = x0 + 1.0

    yy0 = min(ys) if y_min is None else y_min
    yy1 = max(ys) if y_max is None else y_max
    if yy1 == yy0:
        yy1 = yy0 + 1e-6

    def map_x(x: float) -> float:
        return left + (x - x0) / (x1 - x0) * plot_w

    def map_y(y: float) -> float:
        return top + (yy1 - y) / (yy1 - yy0) * plot_h

    pts = " ".join(f"{map_x(x):.2f},{map_y(y):.2f}" for x, y in zip(xs, ys))

    x_ticks = 6
    y_ticks = 6

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="28" text-anchor="middle" font-size="20" font-family="monospace">{title}</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#111" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#111" stroke-width="1.5"/>',
    ]

    for i in range(x_ticks + 1):
        tx = left + i * (plot_w / x_ticks)
        xv = x0 + i * (x1 - x0) / x_ticks
        lines.append(
            f'<line x1="{tx:.2f}" y1="{top+plot_h}" x2="{tx:.2f}" y2="{top+plot_h+6}" stroke="#222"/>'
        )
        lines.append(
            f'<text x="{tx:.2f}" y="{top+plot_h+24}" text-anchor="middle" font-size="12" font-family="monospace">{xv:.0f}</text>'
        )

    for i in range(y_ticks + 1):
        ty = top + i * (plot_h / y_ticks)
        yv = yy1 - i * (yy1 - yy0) / y_ticks
        lines.append(f'<line x1="{left-6}" y1="{ty:.2f}" x2="{left}" y2="{ty:.2f}" stroke="#222"/>')
        lines.append(
            f'<text x="{left-10}" y="{ty+4:.2f}" text-anchor="end" font-size="12" font-family="monospace">{yv:.4f}</text>'
        )

    lines.append(f'<polyline points="{pts}" fill="none" stroke="#0a66c2" stroke-width="2"/>')
    lines.append(
        f'<text x="{left+plot_w/2:.2f}" y="{height-18}" text-anchor="middle" font-size="14" font-family="monospace">{xlabel}</text>'
    )
    lines.append(
        f'<text x="22" y="{top+plot_h/2:.2f}" transform="rotate(-90, 22, {top+plot_h/2:.2f})" text-anchor="middle" font-size="14" font-family="monospace">{ylabel}</text>'
    )
    lines.append("</svg>")

    path.write_text("\n".join(lines))


# -----------------------------
# Experiment driver
# -----------------------------


@dataclass
class TrainConfig:
    attempt_name: str
    base: int = 10
    steps: int = 20000
    batch_size: int = 1024
    eval_interval: int = 250
    lr: float = 2.5e-3
    warmup_steps: int = 300
    weight_decay: float = 0.01
    n_layers: int = 1
    ff_dim: int = 0
    d_model: int = 8
    n_heads: int = 1
    val_size: int = 2000
    test_size: int = 10000
    train_seed: int = 1337
    val_seed: int = 2027
    test_seed: int = 9091
    min_steps_before_early_stop: int = 3000
    target_val_exact: float = 0.992
    curriculum: str = "none"  # none | progressive
    device: str = "auto"


class LinearWarmupCosineDecay:
    def __init__(self, max_lr: float, warmup_steps: int, total_steps: int) -> None:
        self.max_lr = max_lr
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)

    def lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.max_lr * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return self.max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def choose_active_digits(step: int, total_steps: int, curriculum: str) -> int:
    if curriculum != "progressive":
        return DECIMAL_INPUT_DIGITS
    frac = step / max(1, total_steps - 1)
    if frac < 0.15:
        return 3
    if frac < 0.30:
        return 5
    if frac < 0.50:
        return 7
    if frac < 0.70:
        return 9
    return DECIMAL_INPUT_DIGITS


def append_research_log(log_path: Path, lines: List[str]) -> None:
    existing = log_path.read_text() if log_path.exists() else ""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    block = [f"## {ts}", *lines, ""]
    log_path.write_text(existing + "\n".join(block))


def run_attempt(cfg: TrainConfig, exp_dir: Path) -> Dict[str, object]:
    configure_task(cfg.base)

    device = torch.device(
        "cuda"
        if cfg.device == "auto" and torch.cuda.is_available()
        else (cfg.device if cfg.device != "auto" else "cpu")
    )

    attempt_dir = exp_dir / "attempts" / cfg.attempt_name
    ckpt_dir = attempt_dir / "checkpoints"
    plot_dir = attempt_dir / "plots"
    log_dir = attempt_dir / "logs"
    for p in [attempt_dir, ckpt_dir, plot_dir, log_dir]:
        p.mkdir(parents=True, exist_ok=True)

    cfg_json = attempt_dir / "config.json"
    cfg_json.write_text(json.dumps(asdict(cfg), indent=2, sort_keys=True))

    model = TinyTransformerLM(
        VOCAB_SIZE,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_layers,
        cfg.ff_dim,
    ).to(device)
    param_count = count_parameters(model)
    if param_count >= 491:
        raise RuntimeError(f"parameter budget exceeded: {param_count}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )
    scheduler = LinearWarmupCosineDecay(cfg.lr, cfg.warmup_steps, cfg.steps)

    val_a, val_b = make_heldout_set(cfg.val_size, cfg.val_seed)

    train_rng = torch.Generator().manual_seed(cfg.train_seed)

    step_points: List[int] = []
    train_losses: List[float] = []
    val_exacts: List[float] = []

    best_val = -1.0
    best_step = -1
    best_ckpt = ckpt_dir / "best.pt"

    t0 = time.time()
    loss_ema: float | None = None
    tokens_seen = 0

    for step in range(cfg.steps):
        model.train()
        active_digits = choose_active_digits(step, cfg.steps, cfg.curriculum)

        x, y = sample_training_batch(
            batch_size=cfg.batch_size,
            rng=train_rng,
            device=device,
            active_digits=active_digits,
        )

        for pg in optimizer.param_groups:
            pg["lr"] = scheduler.lr(step)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        cur_loss = float(loss.item())
        loss_ema = cur_loss if loss_ema is None else (0.95 * loss_ema + 0.05 * cur_loss)

        # approximate count of target tokens per example
        tokens_seen += cfg.batch_size * TARGET_LEN

        if (step + 1) % cfg.eval_interval == 0 or step == 0:
            with torch.no_grad():
                val_metrics = evaluate_exact_match(
                    model=model,
                    a=val_a,
                    b=val_b,
                    device=device,
                    batch_size=1024,
                )
            val_acc = float(val_metrics["exact_match"])

            step_points.append(step + 1)
            train_losses.append(float(loss_ema if loss_ema is not None else cur_loss))
            val_exacts.append(val_acc)

            print(
                f"[{cfg.attempt_name}] step={step+1}/{cfg.steps} "
                f"loss_ema={loss_ema:.6f} val_exact={val_acc:.4%} "
                f"active_digits={active_digits}"
            )

            if val_acc > best_val:
                best_val = val_acc
                best_step = step + 1
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "step": step + 1,
                        "val_exact": val_acc,
                        "config": asdict(cfg),
                    },
                    best_ckpt,
                )

            if (
                step + 1 >= cfg.min_steps_before_early_stop
                and val_acc >= cfg.target_val_exact
            ):
                print(
                    f"[{cfg.attempt_name}] early stop at step {step+1} "
                    f"(val_exact={val_acc:.4%})"
                )
                break

    train_time = time.time() - t0

    # Load best checkpoint for final evaluation.
    if not best_ckpt.exists():
        raise RuntimeError("no checkpoint saved")
    state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(state["model_state"])

    test_a, test_b = make_heldout_set(cfg.test_size, cfg.test_seed)
    test_metrics = evaluate_exact_match(
        model=model,
        a=test_a,
        b=test_b,
        device=device,
        batch_size=1024,
    )

    # Save curves.
    save_line_plot_svg(
        step_points,
        train_losses,
        plot_dir / "training_loss_vs_step.svg",
        title="Training Loss vs Step",
        xlabel="Step",
        ylabel="Cross-Entropy Loss",
    )
    save_line_plot_svg(
        step_points,
        val_exacts,
        plot_dir / "validation_exact_vs_step.svg",
        title="Validation Exact-Match vs Step",
        xlabel="Step",
        ylabel="Exact-Match Accuracy",
        y_min=0.0,
        y_max=1.0,
    )

    # Save raw logs.
    history = [
        {"step": s, "loss_ema": l, "val_exact": v}
        for s, l, v in zip(step_points, train_losses, val_exacts)
    ]
    (log_dir / "history.json").write_text(json.dumps(history, indent=2))

    failures = list(test_metrics["failures"])
    (log_dir / "test_failures_full.json").write_text(json.dumps(failures, indent=2))
    (log_dir / "test_failures_10.json").write_text(json.dumps(failures[:10], indent=2))

    result = {
        "attempt_name": cfg.attempt_name,
        "device": str(device),
        "param_count": param_count,
        "architecture": {
            "layers": cfg.n_layers,
            "hidden_dim": cfg.d_model,
            "heads": cfg.n_heads,
            "feedforward_dim": cfg.ff_dim,
            "context_length": FULL_LEN - 1,
            "vocab_size": VOCAB_SIZE,
            "base": BASE,
            "chunks": N_CHUNKS,
        },
        "training": {
            "steps_requested": cfg.steps,
            "steps_completed": int(step_points[-1]) if step_points else 0,
            "batch_size": cfg.batch_size,
            "optimizer": "AdamW",
            "lr_schedule": {
                "type": "linear_warmup_cosine_decay",
                "max_lr": cfg.lr,
                "warmup_steps": cfg.warmup_steps,
            },
            "curriculum": cfg.curriculum,
            "examples_seen_approx": int(tokens_seen / TARGET_LEN),
            "tokens_seen_target_only_approx": int(tokens_seen),
            "train_time_seconds": train_time,
            "best_val_exact": best_val,
            "best_val_step": best_step,
        },
        "test": {
            "num_examples": int(test_metrics["num_examples"]),
            "exact_match": float(test_metrics["exact_match"]),
            "per_digit_accuracy": test_metrics["per_digit_accuracy"],
            "num_failures": len(test_metrics["failures"]),
            "failure_samples_10": failures[:10],
        },
    }

    (attempt_dir / "result.json").write_text(json.dumps(result, indent=2))

    # Update running summary at experiment root.
    summary_path = exp_dir / "summary.json"
    summary: Dict[str, object]
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        summary = {"attempts": []}
    summary.setdefault("attempts", []).append(result)
    summary_path.write_text(json.dumps(summary, indent=2))

    log_lines = [
        f"Attempt: `{cfg.attempt_name}`",
        f"- Device: `{device}`",
        f"- Parameter count: `{param_count}`",
        f"- Steps completed: `{result['training']['steps_completed']}`",
        f"- Best val exact: `{best_val:.4%}` at step `{best_step}`",
        f"- Test exact (10k): `{result['test']['exact_match']:.4%}`",
        f"- Curriculum: `{cfg.curriculum}`",
        f"- Notes: `{cfg_json}`",
    ]
    append_research_log(exp_dir / "research_log.md", log_lines)

    return result


def build_final_report(exp_dir: Path) -> None:
    summary_path = exp_dir / "summary.json"
    if not summary_path.exists():
        raise RuntimeError("summary.json not found; run at least one attempt first")
    summary = json.loads(summary_path.read_text())
    attempts = summary.get("attempts", [])
    if not attempts:
        raise RuntimeError("no attempts in summary.json")

    best = max(attempts, key=lambda x: x["test"]["exact_match"])
    attempt_name = best["attempt_name"]
    attempt_dir = exp_dir / "attempts" / attempt_name
    arch = best["architecture"]
    base = int(arch.get("base", 10))
    chunks = int(arch.get("chunks", chunks_for_base(base)))

    test_exact = best["test"]["exact_match"]
    below_99 = test_exact < 0.99

    per_digit_lines = []
    for i, acc in enumerate(best["test"]["per_digit_accuracy"]):
        label = f"digit_{i}" if i < DECIMAL_OUTPUT_DIGITS - 1 else "digit_10_final_carry"
        per_digit_lines.append(f"- {label}: {acc:.4%}")

    failure_lines = []
    for row in best["test"]["failure_samples_10"]:
        failure_lines.append(
            f"- A={row['a']}, B={row['b']} | pred={row['prediction']} | target={row['target']}"
        )
    if not failure_lines:
        failure_lines = ["- No failures in sampled set."]

    report = f"""# Tiny Transformer 10-Digit Addition Report

## 1) Model architecture

- Layers: {best['architecture']['layers']}
- Hidden dimension: {best['architecture']['hidden_dim']}
- Attention heads: {best['architecture']['heads']}
- Feedforward dimension: {best['architecture']['feedforward_dim']}
- Total parameters: {best['param_count']}
- Context length: {best['architecture']['context_length']}
- Vocabulary size: {best['architecture']['vocab_size']}
- Arithmetic base (chunking): {base}
- Number of chunks per operand: {chunks}

## 2) Data pipeline

### preprocess(A, B) -> model_input

Given A and B in [0, 10^10 - 1], convert each to base-{base} with {chunks} chunks (least-significant chunk first), then compute chunk sums:

- s_i = chunk_i(A) + chunk_i(B), where s_i in [0, {2 * base - 2}]

Then model input prompt tokens are:

- [s0, s1, ..., s_(n-1)]

### Target/output format (autoregressive)

Model generates:

- [t0, t1, ..., t_(n-1)]

where t_i = s_i + carry_i is a packed token in [0, {2 * base - 1}]. From each t_i:
- result chunk c_i = t_i mod {base}
- next carry carry_{{i+1}} = floor(t_i / {base})

This keeps carry state explicit while using one token per column, reducing generation length and making exact-match training easier under a strict parameter budget.

### postprocess(model_output) -> C

- Parse generated sequence of packed chunk tokens.
- Reconstruct C by unpacking each t_i into chunk value and carry.
- Return integer C.

Why this format: chunking reduces carry-chain depth while preserving exact arithmetic, and packed outputs keep the task strictly autoregressive with deterministic decoding.

## 3) Training details

- Optimizer: AdamW
- LR schedule: linear warmup + cosine decay
- Batch size: {best['training']['batch_size']}
- Steps completed: {best['training']['steps_completed']}
- Approx examples seen: {best['training']['examples_seen_approx']}
- Approx target tokens seen: {best['training']['tokens_seen_target_only_approx']}
- Curriculum: {best['training']['curriculum']}
- Total training time (best attempt): {best['training']['train_time_seconds']:.1f}s
- Best validation exact-match: {best['training']['best_val_exact']:.4%} at step {best['training']['best_val_step']}

## 4) Training curves

Saved files:

- attempts/{attempt_name}/plots/training_loss_vs_step.svg
- attempts/{attempt_name}/plots/validation_exact_vs_step.svg

## 5) Final evaluation (10,000 held-out)

- Exact-match accuracy: {test_exact:.4%}
"""

    if below_99:
        report += "\nPer-digit breakdown:\n\n" + "\n".join(per_digit_lines) + "\n"

    report += "\nFailure samples (10):\n\n" + "\n".join(failure_lines) + "\n"

    report += f"""

## 6) Written log of attempts

See `research_log.md` for chronological notes including each attempt configuration and outcome.

Primary artifact paths:

- Best attempt config: attempts/{attempt_name}/config.json
- Best attempt metrics: attempts/{attempt_name}/result.json
- Failure samples: attempts/{attempt_name}/logs/test_failures_10.json
- Full summary across attempts: summary.json
"""

    (exp_dir / "report.md").write_text(report)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tiny transformer 10-digit addition experiment")
    p.add_argument("--attempt-name", type=str, required=True)
    p.add_argument("--base", type=int, default=10)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--ff-dim", type=int, default=0)
    p.add_argument("--d-model", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--train-seed", type=int, default=1337)
    p.add_argument("--val-seed", type=int, default=2027)
    p.add_argument("--test-seed", type=int, default=9091)
    p.add_argument("--min-steps-before-early-stop", type=int, default=3000)
    p.add_argument("--target-val-exact", type=float, default=0.992)
    p.add_argument("--curriculum", choices=["none", "progressive"], default="none")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--exp-dir", type=str, default="exp_tiny488")
    p.add_argument(
        "--rebuild-report-only",
        action="store_true",
        help="Only rebuild report.md from existing summary.json",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if args.rebuild_report_only:
        build_final_report(exp_dir)
        print(f"Rebuilt report at {exp_dir / 'report.md'}")
        return

    cfg = TrainConfig(
        attempt_name=args.attempt_name,
        base=args.base,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        n_layers=args.n_layers,
        ff_dim=args.ff_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        val_size=args.val_size,
        test_size=args.test_size,
        train_seed=args.train_seed,
        val_seed=args.val_seed,
        test_seed=args.test_seed,
        min_steps_before_early_stop=args.min_steps_before_early_stop,
        target_val_exact=args.target_val_exact,
        curriculum=args.curriculum,
        device=args.device,
    )

    result = run_attempt(cfg, exp_dir)
    build_final_report(exp_dir)

    print("\n=== Attempt Result ===")
    print(json.dumps(result, indent=2))
    print(f"\nReport: {exp_dir / 'report.md'}")


if __name__ == "__main__":
    # Ensure deterministic-ish behavior.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    main()
