#!/usr/bin/env python3
"""Carry-only tiny recurrent transformer for 10-digit addition (300-param range).

Core idea:
- Prompt tokens are per-column sums s_i in [0,18].
- Model generates only carry bits c_{i+1} in {0,1} for i=0..9.
- postprocess reconstructs final decimal sum from prompt+s carries deterministically.

This reduces output entropy and lets very small models focus on carry propagation.
"""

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
# Constants
# -----------------------------

N_DIGITS = 10
MAX_OPERAND = 10**N_DIGITS

VOCAB_SIZE = 19  # sum tokens 0..18; carry tokens use 0/1 subset
CARRY_CLASSES = 2

PROMPT_LEN = N_DIGITS  # s0..s9
TARGET_LEN = N_DIGITS  # c1..c10
FULL_LEN = PROMPT_LEN + TARGET_LEN
TARGET_PRED_START = PROMPT_LEN - 1


# -----------------------------
# Data format
# -----------------------------


def column_sums(a: int, b: int) -> List[int]:
    aa = a
    bb = b
    sums: List[int] = []
    for _ in range(N_DIGITS):
        sums.append((aa % 10) + (bb % 10))
        aa //= 10
        bb //= 10
    return sums


def preprocess(a: int, b: int) -> List[int]:
    return column_sums(a, b)


def build_carry_targets_from_sums(sums: List[int]) -> List[int]:
    c = 0
    out: List[int] = []
    for s in sums:
        c = 1 if (s + c) >= 10 else 0
        out.append(c)
    return out


def encode_example(a: int, b: int) -> Tuple[List[int], List[int], List[int]]:
    sums = preprocess(a, b)
    carries = build_carry_targets_from_sums(sums)
    full = sums + carries
    return full, sums, carries


def postprocess(full_sequence: List[int]) -> int:
    """Parse [s0..s9,c1..c10] into decimal sum."""
    if len(full_sequence) != FULL_LEN:
        raise ValueError(f"invalid length {len(full_sequence)}")

    sums = full_sequence[:PROMPT_LEN]
    carries = full_sequence[PROMPT_LEN:]

    if any((s < 0 or s > 18) for s in sums):
        raise ValueError("invalid sum token")
    if any((c not in (0, 1)) for c in carries):
        raise ValueError("invalid carry token")

    c_prev = 0
    digits_lsd: List[int] = []
    for i in range(N_DIGITS):
        total = sums[i] + c_prev
        digits_lsd.append(total % 10)
        c_prev = carries[i]

    final_carry = carries[-1]
    out = final_carry * (10**N_DIGITS)
    for i, d in enumerate(digits_lsd):
        out += d * (10**i)
    return out


# -----------------------------
# Model
# -----------------------------


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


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


class TinyRecurrentBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.attn = TinySelfAttention(d_model=d_model, n_heads=n_heads)
        self.ff_up = nn.Linear(d_model, ff_dim, bias=True) if ff_dim > 0 else None
        self.ff_down = nn.Linear(ff_dim, d_model, bias=True) if ff_dim > 0 else None

    def forward(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        h = self.norm(x)
        x = x + scale * self.attn(h)
        if self.ff_up is not None and self.ff_down is not None:
            x = x + scale * self.ff_down(F.gelu(self.ff_up(h)))
        return x


class CarryRecurrentLM(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, recur_steps: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.recur_steps = recur_steps

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.block = TinyRecurrentBlock(d_model=d_model, n_heads=n_heads, ff_dim=ff_dim)
        self.norm_f = RMSNorm(d_model)
        self.carry_head = nn.Linear(d_model, CARRY_CLASSES, bias=True)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        h = self.tok_emb(idx)
        h = h + sinusoidal_positions(seq_len, self.d_model, h.device, h.dtype).unsqueeze(0)

        scale = 1.0 / math.sqrt(float(self.recur_steps))
        for _ in range(self.recur_steps):
            h = self.block(h, scale=scale)

        h = self.norm_f(h)
        return self.carry_head(h)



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
# Batch building
# -----------------------------


def build_full_sequences_from_operands(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape
    bsz = a.numel()

    aa = a.clone()
    bb = b.clone()
    sums = torch.empty((bsz, N_DIGITS), dtype=torch.long)
    for i in range(N_DIGITS):
        sums[:, i] = (aa % 10) + (bb % 10)
        aa //= 10
        bb //= 10

    carries = torch.empty((bsz, N_DIGITS), dtype=torch.long)
    c = torch.zeros((bsz,), dtype=torch.long)
    for i in range(N_DIGITS):
        c = ((sums[:, i] + c) >= 10).long()
        carries[:, i] = c

    full = torch.empty((bsz, FULL_LEN), dtype=torch.long)
    full[:, :PROMPT_LEN] = sums
    full[:, PROMPT_LEN:] = carries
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
# Eval
# -----------------------------


def greedy_generate_carries(model: CarryRecurrentLM, prompts: torch.Tensor, steps: int) -> torch.Tensor:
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
    model: CarryRecurrentLM,
    a: torch.Tensor,
    b: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> Dict[str, object]:
    model.eval()
    n = a.numel()

    exact_total = 0
    carry_seq_exact_total = 0

    per_digit_correct = torch.zeros((N_DIGITS + 1,), dtype=torch.long)
    per_digit_total = torch.zeros((N_DIGITS + 1,), dtype=torch.long)

    failures: List[Dict[str, object]] = []

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            aa = a[start:end]
            bb = b[start:end]
            full = build_full_sequences_from_operands(aa, bb)

            prompts = full[:, :PROMPT_LEN].to(device)
            target_carries = full[:, PROMPT_LEN:].to(device)

            pred_carries = greedy_generate_carries(model, prompts, TARGET_LEN)
            carry_seq_exact = (pred_carries == target_carries).all(dim=1)
            carry_seq_exact_total += int(carry_seq_exact.sum().item())

            pc = pred_carries.cpu()
            tc = target_carries.cpu()
            pp = prompts.cpu()

            for i in range(pc.size(0)):
                sums = pp[i].tolist()
                pred_c = pc[i].tolist()
                true_c = tc[i].tolist()

                gt = int(aa[i].item() + bb[i].item())

                pred_sum = postprocess(sums + pred_c)
                is_exact = pred_sum == gt
                if is_exact:
                    exact_total += 1

                pred_digits = [int(c) for c in str(pred_sum).zfill(N_DIGITS + 1)]
                true_digits = [int(c) for c in str(gt).zfill(N_DIGITS + 1)]
                for j in range(N_DIGITS + 1):
                    per_digit_total[j] += 1
                    if pred_digits[j] == true_digits[j]:
                        per_digit_correct[j] += 1

                if not is_exact and len(failures) < 200:
                    failures.append(
                        {
                            "a": int(aa[i].item()),
                            "b": int(bb[i].item()),
                            "target": str(gt),
                            "prediction": str(pred_sum),
                            "sum_tokens": sums,
                            "target_carries": true_c,
                            "pred_carries": pred_c,
                        }
                    )

    exact_acc = exact_total / n
    carry_seq_exact = carry_seq_exact_total / n
    per_digit_acc = [
        (int(c.item()) / int(t.item())) if t.item() > 0 else 0.0
        for c, t in zip(per_digit_correct, per_digit_total)
    ]
    return {
        "num_examples": n,
        "exact_match": exact_acc,
        "carry_sequence_exact": carry_seq_exact,
        "per_digit_accuracy": per_digit_acc,
        "failures": failures,
    }


# -----------------------------
# Plotting helper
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
# Training runner
# -----------------------------


@dataclass
class TrainConfig:
    attempt_name: str
    steps: int = 30000
    batch_size: int = 2048
    eval_interval: int = 1000
    lr: float = 0.004
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    d_model: int = 6
    n_heads: int = 1
    ff_dim: int = 0
    recur_steps: int = 4
    val_size: int = 2000
    test_size: int = 10000
    train_seed: int = 1337
    val_seed: int = 2027
    test_seed: int = 9091
    min_steps_before_early_stop: int = 10000
    target_val_exact: float = 0.995
    curriculum: str = "none"
    device: str = "auto"


class LinearWarmupCosineDecay:
    def __init__(self, max_lr: float, warmup_steps: int, total_steps: int) -> None:
        self.max_lr = max_lr
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)

    def lr(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.max_lr * (step + 1) / self.warmup_steps
        p = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        p = min(max(p, 0.0), 1.0)
        return self.max_lr * 0.5 * (1.0 + math.cos(math.pi * p))


def choose_active_digits(step: int, total_steps: int, curriculum: str) -> int:
    if curriculum != "progressive":
        return 10
    frac = step / max(1, total_steps - 1)
    if frac < 0.15:
        return 3
    if frac < 0.30:
        return 5
    if frac < 0.50:
        return 7
    if frac < 0.70:
        return 9
    return 10


def append_research_log(path: Path, lines: List[str]) -> None:
    existing = path.read_text() if path.exists() else ""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(existing + "\n".join([f"## {ts}", *lines, ""]))



def run_attempt(cfg: TrainConfig, exp_dir: Path) -> Dict[str, object]:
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

    (attempt_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, sort_keys=True))

    model = CarryRecurrentLM(
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        ff_dim=cfg.ff_dim,
        recur_steps=cfg.recur_steps,
    ).to(device)
    params = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )
    sched = LinearWarmupCosineDecay(cfg.lr, cfg.warmup_steps, cfg.steps)

    val_a, val_b = make_heldout_set(cfg.val_size, cfg.val_seed)
    rng = torch.Generator().manual_seed(cfg.train_seed)

    steps: List[int] = []
    losses: List[float] = []
    val_exacts: List[float] = []
    val_carry_exacts: List[float] = []

    best_val = -1.0
    best_step = -1
    best_ckpt = ckpt_dir / "best.pt"

    t0 = time.time()
    loss_ema: float | None = None
    tokens_seen = 0

    for step in range(cfg.steps):
        model.train()
        active_digits = choose_active_digits(step, cfg.steps, cfg.curriculum)
        x, y = sample_training_batch(cfg.batch_size, rng, device, active_digits)

        for pg in optimizer.param_groups:
            pg["lr"] = sched.lr(step)

        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, CARRY_CLASSES), y.reshape(-1), ignore_index=-100)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        cur_loss = float(loss.item())
        loss_ema = cur_loss if loss_ema is None else (0.95 * loss_ema + 0.05 * cur_loss)
        tokens_seen += cfg.batch_size * TARGET_LEN

        if (step + 1) % cfg.eval_interval == 0 or step == 0:
            with torch.no_grad():
                vm = evaluate_exact_match(model, val_a, val_b, device=device, batch_size=1024)
            v = float(vm["exact_match"])
            vc = float(vm["carry_sequence_exact"])

            steps.append(step + 1)
            losses.append(float(loss_ema if loss_ema is not None else cur_loss))
            val_exacts.append(v)
            val_carry_exacts.append(vc)

            print(
                f"[{cfg.attempt_name}] step={step+1}/{cfg.steps} "
                f"loss_ema={loss_ema:.6f} val_exact={v:.4%} carry_exact={vc:.4%} "
                f"active_digits={active_digits}"
            )

            if v > best_val:
                best_val = v
                best_step = step + 1
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "step": step + 1,
                        "val_exact": v,
                        "config": asdict(cfg),
                    },
                    best_ckpt,
                )

            if step + 1 >= cfg.min_steps_before_early_stop and v >= cfg.target_val_exact:
                print(
                    f"[{cfg.attempt_name}] early stop at step {step+1} "
                    f"(val_exact={v:.4%})"
                )
                break

    train_time = time.time() - t0

    state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(state["model_state"])

    test_a, test_b = make_heldout_set(cfg.test_size, cfg.test_seed)
    tm = evaluate_exact_match(model, test_a, test_b, device=device, batch_size=1024)

    save_line_plot_svg(
        steps,
        losses,
        plot_dir / "training_loss_vs_step.svg",
        title="Training Loss vs Step",
        xlabel="Step",
        ylabel="Carry CE Loss",
    )
    save_line_plot_svg(
        steps,
        val_exacts,
        plot_dir / "validation_exact_vs_step.svg",
        title="Validation Exact-Match vs Step",
        xlabel="Step",
        ylabel="Exact-Match Accuracy",
        y_min=0.0,
        y_max=1.0,
    )
    save_line_plot_svg(
        steps,
        val_carry_exacts,
        plot_dir / "validation_carry_exact_vs_step.svg",
        title="Validation Carry-Sequence Exact vs Step",
        xlabel="Step",
        ylabel="Carry Sequence Exact",
        y_min=0.0,
        y_max=1.0,
    )

    history = [
        {"step": s, "loss_ema": l, "val_exact": ve, "val_carry_exact": vc}
        for s, l, ve, vc in zip(steps, losses, val_exacts, val_carry_exacts)
    ]
    (log_dir / "history.json").write_text(json.dumps(history, indent=2))
    (log_dir / "test_failures_full.json").write_text(json.dumps(tm["failures"], indent=2))
    (log_dir / "test_failures_10.json").write_text(json.dumps(tm["failures"][:10], indent=2))

    result = {
        "attempt_name": cfg.attempt_name,
        "device": str(device),
        "param_count": params,
        "architecture": {
            "type": "carry_only_recurrent_transformer",
            "layers_materialized": 1,
            "recurrent_unroll_steps": cfg.recur_steps,
            "hidden_dim": cfg.d_model,
            "heads": cfg.n_heads,
            "feedforward_dim": cfg.ff_dim,
            "context_length": FULL_LEN - 1,
            "vocab_size": VOCAB_SIZE,
        },
        "tokenization": {
            "prompt": "[s0..s9], s_i in [0,18]",
            "target": "[c1..c10], carry bits only",
        },
        "training": {
            "steps_requested": cfg.steps,
            "steps_completed": int(steps[-1]) if steps else 0,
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
            "num_examples": int(tm["num_examples"]),
            "exact_match": float(tm["exact_match"]),
            "carry_sequence_exact": float(tm["carry_sequence_exact"]),
            "per_digit_accuracy": tm["per_digit_accuracy"],
            "num_failures": len(tm["failures"]),
            "failure_samples_10": tm["failures"][:10],
        },
    }

    (attempt_dir / "result.json").write_text(json.dumps(result, indent=2))

    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        summary = {"attempts": []}
    summary.setdefault("attempts", []).append(result)
    summary_path.write_text(json.dumps(summary, indent=2))

    append_research_log(
        exp_dir / "research_log.md",
        [
            f"Attempt: `{cfg.attempt_name}`",
            f"- Params: `{params}`",
            f"- d_model/ff/recur: `{cfg.d_model}/{cfg.ff_dim}/{cfg.recur_steps}`",
            f"- Best val exact: `{best_val:.4%}` @ step `{best_step}`",
            f"- Test exact (10k): `{tm['exact_match']:.4%}`",
            f"- Test carry-seq exact (10k): `{tm['carry_sequence_exact']:.4%}`",
            f"- Notes: `{attempt_dir / 'config.json'}`",
        ],
    )

    return result



def build_report(exp_dir: Path) -> None:
    summary_path = exp_dir / "summary.json"
    if not summary_path.exists():
        raise RuntimeError("summary.json missing")

    summary = json.loads(summary_path.read_text())
    attempts = summary.get("attempts", [])
    if not attempts:
        raise RuntimeError("no attempts")

    best = max(attempts, key=lambda x: x["test"]["exact_match"])
    attempt_name = best["attempt_name"]

    failure_lines = []
    for row in best["test"]["failure_samples_10"]:
        failure_lines.append(
            f"- A={row['a']}, B={row['b']} | pred={row['prediction']} | target={row['target']}"
        )
    if not failure_lines:
        failure_lines = ["- No failures in sampled set."]
    failure_block = "\n".join(failure_lines)

    report = f"""# Carry-Only 300-Range Tiny Transformer Report

## Best attempt

- Attempt: `{attempt_name}`
- Parameter count: `{best['param_count']}`
- Test exact-match on 10,000 held-out: `{best['test']['exact_match']:.4%}`
- Test carry-sequence exact on 10,000 held-out: `{best['test']['carry_sequence_exact']:.4%}`

## Architecture

- Type: `{best['architecture']['type']}`
- Materialized layers: `{best['architecture']['layers_materialized']}`
- Recurrent unroll steps: `{best['architecture']['recurrent_unroll_steps']}`
- Hidden dim: `{best['architecture']['hidden_dim']}`
- Heads: `{best['architecture']['heads']}`
- FF dim: `{best['architecture']['feedforward_dim']}`
- Context length: `{best['architecture']['context_length']}`
- Vocab size: `{best['architecture']['vocab_size']}`

## Tokenization Innovation

- Prompt tokens: column sums `[s0..s9]`.
- Model outputs only carry bits `[c1..c10]` autoregressively.
- Decimal digits are reconstructed deterministically from prompt sums and predicted carries.

This shifts learning burden from full digit generation to carry dynamics.

## Curves

- `attempts/{attempt_name}/plots/training_loss_vs_step.svg`
- `attempts/{attempt_name}/plots/validation_exact_vs_step.svg`
- `attempts/{attempt_name}/plots/validation_carry_exact_vs_step.svg`

## Failure samples (10)

{failure_block}

## Logs

- `research_log.md`
- `summary.json`
"""

    (exp_dir / "report.md").write_text(report)



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Carry-only tiny recurrent experiment")
    p.add_argument("--attempt-name", type=str, required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--eval-interval", type=int, default=1000)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--d-model", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=1)
    p.add_argument("--ff-dim", type=int, default=0)
    p.add_argument("--recur-steps", type=int, default=4)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--train-seed", type=int, default=1337)
    p.add_argument("--val-seed", type=int, default=2027)
    p.add_argument("--test-seed", type=int, default=9091)
    p.add_argument("--min-steps-before-early-stop", type=int, default=10000)
    p.add_argument("--target-val-exact", type=float, default=0.995)
    p.add_argument("--curriculum", choices=["none", "progressive"], default="none")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--exp-dir", type=str, default="exp_300carry")
    p.add_argument("--rebuild-report-only", action="store_true")
    return p.parse_args()



def main() -> None:
    args = parse_args()
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if args.rebuild_report_only:
        build_report(exp_dir)
        print(f"Rebuilt report at {exp_dir / 'report.md'}")
        return

    cfg = TrainConfig(
        attempt_name=args.attempt_name,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        recur_steps=args.recur_steps,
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
    build_report(exp_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(0)
    main()
