"""CUDA/CPU training loop for autoresearch."""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import math
import time
from dataclasses import asdict

import torch

from experiment.config import (
    MAX_SEQ_LEN, TIME_BUDGET,
    build_model_config, get_lr_multiplier, get_muon_momentum, get_weight_decay,
)
from experiment.cuda.model import GPT
from experiment.cuda.backend import CudaBackend, CpuBackend
from experiment.wandb_utils import wandb_init, wandb_log, wandb_finish
from prepare import Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 128
MAX_STEPS = 8
TAU_MAX = 0.01

TOTAL_BATCH_SIZE = 2**19
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

DEPTH = 8
DEVICE_BATCH_SIZE = 32


def main():
    t_start = time.time()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")

    # Backend detection
    if torch.cuda.is_available():
        backend = CudaBackend()
    else:
        backend = CpuBackend()

    device = backend.device
    autocast_ctx = backend.get_autocast_context()
    peak_flops = backend.get_peak_flops()
    attn_fn = backend.get_attention_fn()

    if device.type == "cuda":
        torch.cuda.manual_seed(42)

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocab size: {vocab_size:,}")

    config = build_model_config(
        DEPTH, vocab_size,
        max_steps=MAX_STEPS, tau_max=TAU_MAX,
        aspect_ratio=ASPECT_RATIO, head_dim=HEAD_DIM,
    )
    print(f"Model config: {asdict(config)}")

    with torch.device("meta"):
        model = GPT(config, attn_fn=attn_fn)
    model.to_empty(device=device)
    model.init_weights()

    param_counts = model.num_scaling_params()
    print("Parameter counts:")
    for key, value in param_counts.items():
        print(f"  {key:24s}: {value:,}")
    num_params = param_counts["total"]
    num_flops_per_token = model.estimate_flops()
    print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    wandb_init({
        "depth": DEPTH, "max_steps": MAX_STEPS, "tau_max": TAU_MAX,
        "aspect_ratio": ASPECT_RATIO, "head_dim": HEAD_DIM,
        "total_batch_size": TOTAL_BATCH_SIZE, "device_batch_size": DEVICE_BATCH_SIZE,
        "embedding_lr": EMBEDDING_LR, "unembedding_lr": UNEMBEDDING_LR,
        "matrix_lr": MATRIX_LR, "scalar_lr": SCALAR_LR,
        "weight_decay": WEIGHT_DECAY, "adam_betas": ADAM_BETAS,
        "warmup_ratio": WARMUP_RATIO, "warmdown_ratio": WARMDOWN_RATIO,
        "num_params": num_params, "time_budget": TIME_BUDGET,
    }, device_tag="cuda")

    tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

    optimizer = model.setup_optimizer(
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        scalar_lr=SCALAR_LR,
        adam_betas=ADAM_BETAS,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
    )

    if backend.use_compile:
        model = torch.compile(model, dynamic=False)

    train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train", backend)
    x, y, epoch = next(train_loader)

    print(f"Time budget: {TIME_BUDGET}s")
    print(f"Gradient accumulation steps: {grad_accum_steps}")

    # Training loop
    t_start_training = time.time()
    smooth_train_loss = 0
    total_training_time = 0
    step = 0

    while True:
        backend.synchronize()
        t0 = time.time()

        progress = min(total_training_time / TIME_BUDGET, 1.0)

        for micro_step in range(grad_accum_steps):
            with autocast_ctx:
                loss = model(x, y, progress=progress)
            train_loss = loss.detach()
            loss = loss / grad_accum_steps
            loss.backward()
            x, y, epoch = next(train_loader)

        lrm = get_lr_multiplier(progress, WARMUP_RATIO, WARMDOWN_RATIO, FINAL_LR_FRAC)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(progress, WEIGHT_DECAY)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        optimizer.step()
        model.zero_grad(set_to_none=True)

        # Access expected_steps from ACTLoop (works with or without torch.compile)
        raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
        expected_steps_f = raw_model.act_loop._expected_steps.item()

        train_loss_f = train_loss.item()
        if math.isnan(train_loss_f) or train_loss_f > 100:
            print("FAIL")
            exit(1)

        backend.synchronize()
        t1 = time.time()
        dt = t1 - t0

        if step > 10:
            total_training_time += dt

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
        mfu = (
            100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / peak_flops
            if peak_flops > 0
            else float("nan")
        )
        remaining = max(0, TIME_BUDGET - total_training_time)

        print(
            f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"steps: {expected_steps_f:.1f}/{MAX_STEPS} | "
            f"lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
            f"mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ",
            end="",
            flush=True,
        )

        wandb_log({
            "train/loss": debiased_smooth_loss,
            "train/raw_loss": train_loss_f,
            "train/expected_steps": expected_steps_f,
            "train/lrm": lrm,
            "perf/dt_ms": dt * 1000,
            "perf/tok_per_sec": tok_per_sec,
            "perf/mfu": mfu,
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
        if step > 10 and total_training_time >= TIME_BUDGET:
            break

    print()
    total_tokens = step * TOTAL_BATCH_SIZE

    model.eval()
    with torch.no_grad(), autocast_ctx:
        val_bpb = evaluate_bpb(model, tokenizer, DEVICE_BATCH_SIZE, backend)

    t_end = time.time()
    startup_time = t_start_training - t_start
    steady_state_mfu = (
        100 * num_flops_per_token * TOTAL_BATCH_SIZE * (step - 10) / total_training_time / peak_flops
        if total_training_time > 0 and peak_flops > 0
        else 0
    )
    peak_vram_mb = backend.get_peak_memory_mb()

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"mfu_percent:      {steady_state_mfu:.2f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.1f}")
    print(f"depth:            {DEPTH}")
    print(f"max_steps:        {MAX_STEPS}")
    print(f"avg_steps:        {expected_steps_f:.1f}/{MAX_STEPS}")

    wandb_log({
        "final/val_bpb": val_bpb,
        "final/training_seconds": total_training_time,
        "final/total_seconds": t_end - t_start,
        "final/peak_vram_mb": peak_vram_mb,
        "final/mfu_percent": steady_state_mfu,
        "final/total_tokens_M": total_tokens / 1e6,
        "final/num_steps": step,
    }, step=step)
    wandb_finish()
