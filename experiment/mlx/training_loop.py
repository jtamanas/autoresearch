"""MLX training loop for autoresearch on Apple Silicon."""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import math
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from experiment.config import (
    MAX_SEQ_LEN, TIME_BUDGET,
    build_model_config, get_lr_multiplier,
)
from experiment.mlx.model import GPT
from experiment.mlx.optimizer import AdamW
from experiment.mlx.backend import MLXBackend
from experiment.wandb_utils import wandb_init, wandb_log, wandb_finish
from prepare import Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# Hyperparameters (MLX-specific defaults)
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"

TOTAL_BATCH_SIZE = 2**16   # smaller for Apple Silicon
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

DEPTH = 4               # smaller for Apple Silicon
DEVICE_BATCH_SIZE = 16
FINAL_EVAL_BATCH_SIZE = 16
STARTUP_EXCLUDE_STEPS = 1


def main():
    t_start = time.time()
    backend = MLXBackend()
    backend.seed(42)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train", backend)
    x, y, epoch = next(train_loader)
    t_data = time.time()
    print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

    config = build_model_config(DEPTH, vocab_size, ASPECT_RATIO, HEAD_DIM, WINDOW_PATTERN)

    model = GPT(config)
    model.init_weights()
    mx.eval(model.parameters())
    num_params = sum(param.size for _, param in tree_flatten(model.parameters()))

    wandb_init({
        "depth": DEPTH, "aspect_ratio": ASPECT_RATIO, "head_dim": HEAD_DIM,
        "window_pattern": WINDOW_PATTERN,
        "total_batch_size": TOTAL_BATCH_SIZE, "device_batch_size": DEVICE_BATCH_SIZE,
        "embedding_lr": EMBEDDING_LR, "unembedding_lr": UNEMBEDDING_LR,
        "matrix_lr": MATRIX_LR, "scalar_lr": SCALAR_LR,
        "weight_decay": WEIGHT_DECAY, "adam_betas": ADAM_BETAS,
        "warmup_ratio": WARMUP_RATIO, "warmdown_ratio": WARMDOWN_RATIO,
        "num_params": num_params, "time_budget": TIME_BUDGET,
    }, device_tag="mlx")

    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

    optimizer = AdamW(
        model,
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
        adam_betas=ADAM_BETAS,
        scalar_lr=SCALAR_LR,
    )

    loss_grad_fn = nn.value_and_grad(model, lambda mdl, inp, tgt: mdl(inp, targets=tgt))

    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Gradient accumulation steps: {grad_accum_steps}")

    smooth_train_loss = 0.0
    total_training_time = 0.0
    step = 0
    t_compiled = None

    while True:
        t0 = time.time()
        accum_grads = None
        train_loss = None

        for _ in range(grad_accum_steps):
            loss, grads = loss_grad_fn(model, x, y)
            mx.eval(loss, grads)
            if t_compiled is None:
                t_compiled = time.time()
                print(f"Model compiled in {t_compiled - t_data:.1f}s")
            train_loss = loss
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
            x, y, epoch = next(train_loader)

        if grad_accum_steps > 1:
            accum_grads = tree_map(lambda g: g * (1.0 / grad_accum_steps), accum_grads)

        progress = min(total_training_time / TIME_BUDGET, 1.0)
        lrm = get_lr_multiplier(progress, WARMUP_RATIO, WARMDOWN_RATIO, FINAL_LR_FRAC)
        optimizer.set_lr_multiplier(lrm)
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), *optimizer.state)

        train_loss_f = float(train_loss.item())
        if train_loss_f > 100:
            print("FAIL")
            raise SystemExit(1)

        dt = time.time() - t0
        if step >= STARTUP_EXCLUDE_STEPS:
            total_training_time += dt

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
        remaining = max(0.0, TIME_BUDGET - total_training_time)

        print(
            f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
            f"epoch: {epoch} | remaining: {remaining:.0f}s    ",
            end="",
            flush=True,
        )

        wandb_log({
            "train/loss": debiased_smooth_loss,
            "train/raw_loss": train_loss_f,
            "train/lrm": lrm,
            "perf/dt_ms": dt * 1000,
            "perf/tok_per_sec": tok_per_sec,
            "progress": progress,
            "epoch": epoch,
        }, step=step)

        if step == 0:
            gc.collect()
            gc.freeze()
            gc.disable()
        elif (step + 1) % 5000 == 0:
            gc.collect()

        step += 1
        if step >= STARTUP_EXCLUDE_STEPS and total_training_time >= TIME_BUDGET:
            break

    print()
    total_tokens = step * TOTAL_BATCH_SIZE

    print("Starting final eval...")
    val_bpb = evaluate_bpb(model, tokenizer, FINAL_EVAL_BATCH_SIZE, backend)

    t_end = time.time()
    peak_vram_mb = backend.get_peak_memory_mb()

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"mfu_percent:      0.00")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")

    wandb_log({
        "final/val_bpb": val_bpb,
        "final/training_seconds": total_training_time,
        "final/total_seconds": t_end - t_start,
        "final/peak_vram_mb": peak_vram_mb,
        "final/total_tokens_M": total_tokens / 1e6,
        "final/num_steps": step,
    }, step=step)
    wandb_finish()
