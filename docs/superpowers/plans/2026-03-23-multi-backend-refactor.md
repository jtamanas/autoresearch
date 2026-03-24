# Multi-Backend Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor autoresearch to support both CUDA/PyTorch and MLX/Apple Silicon backends under a unified `experiment/` directory with shared config and infrastructure.

**Architecture:** Shared config contract (`experiment/config.py`) defines GPTConfig, hyperparameter defaults, and schedule functions. Per-backend directories (`experiment/cuda/`, `experiment/mlx/`) contain framework-specific model, optimizer, backend, and training loop implementations. `prepare.py` gains a backend parameter for tensor creation. `train.py` becomes a thin platform dispatcher.

**Tech Stack:** Python, PyTorch, MLX, pytest

**Spec:** `docs/superpowers/specs/2026-03-23-multi-backend-refactor-design.md`

---

## File Structure

After this refactor, the directory layout will be:

```
autoresearch/
├── train.py                          # thin dispatcher (rewritten)
├── prepare.py                        # backend-parameterized (modified)
├── program.md                        # updated agent instructions
├── experiment/
│   ├── __init__.py
│   ├── config.py                     # GPTConfig, constants, schedules (new)
│   ├── cuda/
│   │   ├── __init__.py
│   │   ├── model.py                  # from models/gpt.py (moved)
│   │   ├── optimizer.py              # from optimizers/muon_adamw.py (moved)
│   │   ├── backend.py                # from backends/ (merged + extended)
│   │   ├── training_loop.py          # from train.py training loop (extracted)
│   │   └── tests/
│   │       ├── __init__.py
│   │       ├── conftest.py           # from tests/conftest.py (moved)
│   │       ├── test_model.py         # from tests/test_model.py (moved)
│   │       ├── test_optimizer.py     # from tests/test_optimizer.py (moved)
│   │       ├── test_backend.py       # from tests/test_backends.py (rewritten)
│   │       └── test_integration.py   # from tests/test_integration.py (moved)
│   └── mlx/
│       ├── __init__.py
│       ├── model.py                  # from trevin-creator fork (ported)
│       ├── optimizer.py              # from trevin-creator fork (ported)
│       ├── backend.py                # new MLXBackend
│       ├── training_loop.py          # from trevin-creator fork (ported)
│       └── tests/
│           ├── __init__.py
│           ├── test_model.py         # new
│           └── test_integration.py   # new
```

Old directories deleted: `backends/`, `models/`, `optimizers/`, `tests/`

---

### Task 1: Create directory structure and `experiment/config.py`

**Files:**
- Create: `experiment/__init__.py`
- Create: `experiment/config.py`
- Create: `experiment/cuda/__init__.py`
- Create: `experiment/cuda/tests/__init__.py`
- Create: `experiment/mlx/__init__.py`
- Create: `experiment/mlx/tests/__init__.py`

This task extracts GPTConfig, constants, hyperparameter defaults, and schedule functions into the shared config module. Both backends will import from here.

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p experiment/cuda/tests experiment/mlx/tests
```

- [ ] **Step 2: Create `__init__.py` files**

Create empty `__init__.py` for all new packages:

```python
# experiment/__init__.py
# experiment/cuda/__init__.py
# experiment/cuda/tests/__init__.py
# experiment/mlx/__init__.py
# experiment/mlx/tests/__init__.py
```

All empty files.

- [ ] **Step 3: Write `experiment/config.py`**

Extract from `train.py` and `prepare.py`:

```python
"""Shared config contract: GPTConfig, constants, hyperparameter defaults, schedules."""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Fixed constants (originally in prepare.py)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048
TIME_BUDGET = 300
EVAL_TOKENS = 40 * 524288

# ---------------------------------------------------------------------------
# GPTConfig
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"

# ---------------------------------------------------------------------------
# Hyperparameter defaults
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 128
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

# ---------------------------------------------------------------------------
# Shared functions
# ---------------------------------------------------------------------------

def build_model_config(depth, vocab_size, aspect_ratio=ASPECT_RATIO, head_dim=HEAD_DIM, window_pattern="SSSL"):
    """Compute model dimensions from depth and aspect ratio."""
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=window_pattern,
    )

def get_lr_multiplier(progress, warmup_ratio=WARMUP_RATIO, warmdown_ratio=WARMDOWN_RATIO, final_lr_frac=FINAL_LR_FRAC):
    """LR schedule: warmup -> constant -> warmdown."""
    if progress < warmup_ratio:
        return progress / warmup_ratio if warmup_ratio > 0 else 1.0
    elif progress < 1.0 - warmdown_ratio:
        return 1.0
    else:
        cooldown = (1.0 - progress) / warmdown_ratio
        return cooldown * 1.0 + (1 - cooldown) * final_lr_frac

def get_muon_momentum(step):
    """Momentum ramp: 0.85 -> 0.95 over 300 steps."""
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def get_weight_decay(progress, base_wd):
    """Linearly decay weight decay to 0."""
    return base_wd * (1 - progress)
```

- [ ] **Step 4: Verify config module imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.config import GPTConfig, MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS, build_model_config, get_lr_multiplier, get_muon_momentum, get_weight_decay; print('OK')"`
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add experiment/
git commit -m "Create experiment/ directory structure and shared config module

Extract GPTConfig, constants (MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS),
hyperparameter defaults, build_model_config, and schedule functions
into experiment/config.py as the shared contract between backends."
```

---

### Task 2: Move CUDA model to `experiment/cuda/model.py`

**Files:**
- Create: `experiment/cuda/model.py` (from `models/gpt.py`)

Copy `models/gpt.py` to `experiment/cuda/model.py` with one change: import `GPTConfig` from `experiment.config` instead of defining it locally.

- [ ] **Step 1: Copy model file**

Copy `models/gpt.py` to `experiment/cuda/model.py`.

- [ ] **Step 2: Update imports in `experiment/cuda/model.py`**

Replace the local `GPTConfig` dataclass definition with an import:

```python
# Remove the GPTConfig dataclass definition (lines 12-19 of models/gpt.py)
# Add this import at the top:
from experiment.config import GPTConfig
```

Keep all other code identical: `norm`, `has_ve`, `apply_rotary_emb`, `CausalSelfAttention`, `MLP`, `Block`, `GPT`.

The `setup_optimizer` method in `GPT` currently does `from optimizers import MuonAdamW`. Change to:

```python
from experiment.cuda.optimizer import MuonAdamW
```

- [ ] **Step 3: Verify model imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.cuda.model import GPT, GPTConfig; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add experiment/cuda/model.py
git commit -m "Move CUDA model to experiment/cuda/model.py

Import GPTConfig from shared config. Update optimizer import path."
```

---

### Task 3: Move CUDA optimizer to `experiment/cuda/optimizer.py`

**Files:**
- Create: `experiment/cuda/optimizer.py` (from `optimizers/muon_adamw.py`)

- [ ] **Step 1: Copy optimizer file**

Copy `optimizers/muon_adamw.py` to `experiment/cuda/optimizer.py`. No changes needed — the optimizer has no imports from the old module structure.

- [ ] **Step 2: Verify optimizer imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.cuda.optimizer import MuonAdamW; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add experiment/cuda/optimizer.py
git commit -m "Move CUDA optimizer to experiment/cuda/optimizer.py"
```

---

### Task 4: Create `experiment/cuda/backend.py`

**Files:**
- Create: `experiment/cuda/backend.py` (merge `backends/cuda_backend.py` + `backends/cpu_backend.py` + new dataloader/eval methods)

This merges the existing backends and adds the new `create_dataloader_buffers`, `fill_batch`, and `load_token_bytes` methods specified in the design.

- [ ] **Step 1: Write `experiment/cuda/backend.py`**

```python
"""CUDA and CPU backend implementations with dataloader/eval support."""

import contextlib
import os
from typing import Optional, Callable

import torch

# H100 BF16 theoretical peak FLOPs
H100_BF16_PEAK_FLOPS = 989.5e12


def _load_flash_attn3():
    """Load Flash Attention 3 kernel, falling back gracefully if unavailable."""
    try:
        from kernels import get_kernel
        cap = torch.cuda.get_device_capability()
        repo = (
            "varunneal/flash-attention-3"
            if cap == (9, 0)
            else "kernels-community/flash-attn3"
        )
        fa3 = get_kernel(repo).flash_attn_interface
        return fa3
    except Exception:
        return None


class CudaBackend:
    """NVIDIA CUDA backend using bfloat16 and Flash Attention 3."""

    def __init__(self):
        self._fa3 = _load_flash_attn3()
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.use_compile = True
        self.peak_flops = H100_BF16_PEAK_FLOPS

    def get_autocast_context(self):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    def get_attention_fn(self) -> Optional[Callable]:
        if self._fa3 is not None:
            return self._fa3.flash_attn_func
        return None

    def get_peak_flops(self) -> float:
        return self.peak_flops

    def get_peak_memory_mb(self) -> float:
        return torch.cuda.max_memory_allocated() / 1024 / 1024

    def synchronize(self):
        torch.cuda.synchronize()

    def seed(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def create_dataloader_buffers(self, B, T):
        """Pre-allocate pinned CPU buffer + GPU buffer for async copy."""
        row_buffer = torch.empty((B, T + 1), dtype=torch.long)
        cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
        gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
        return {
            "row_buffer": row_buffer,
            "cpu_buffer": cpu_buffer,
            "gpu_buffer": gpu_buffer,
        }

    def fill_batch(self, buffers, row_data, B, T):
        """Convert row_data (list of B lists of T+1 ints) to GPU tensors via async copy."""
        row_buffer = buffers["row_buffer"]
        for i, row in enumerate(row_data):
            row_buffer[i] = torch.tensor(row, dtype=torch.long)
        cpu_buffer = buffers["cpu_buffer"]
        gpu_buffer = buffers["gpu_buffer"]
        cpu_inputs = cpu_buffer[:B * T].view(B, T)
        cpu_targets = cpu_buffer[B * T:].view(B, T)
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        inputs = gpu_buffer[:B * T].view(B, T)
        targets = gpu_buffer[B * T:].view(B, T)
        return inputs, targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval."""
        from prepare import TOKENIZER_DIR
        import numpy as np
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return torch.from_numpy(np.load(path)).to(device="cuda")
        # Fallback: legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        with open(path_pt, "rb") as f:
            return torch.load(f, map_location="cuda")


class CpuBackend:
    """CPU fallback backend using float32."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.use_compile = False  # not part of cross-backend protocol; CUDA-specific
        self.peak_flops = 0.0

    def get_autocast_context(self):
        return contextlib.nullcontext()

    def get_attention_fn(self) -> Optional[Callable]:
        return None

    def get_peak_flops(self) -> float:
        return 0.0

    def get_peak_memory_mb(self) -> float:
        return 0.0

    def synchronize(self):
        pass

    def seed(self, seed: int):
        torch.manual_seed(seed)

    def create_dataloader_buffers(self, B, T):
        """Pre-allocate CPU buffers (no pinning needed)."""
        row_buffer = torch.empty((B, T + 1), dtype=torch.long)
        cpu_buffer = torch.empty(2 * B * T, dtype=torch.long)
        return {
            "row_buffer": row_buffer,
            "cpu_buffer": cpu_buffer,
            "gpu_buffer": cpu_buffer,  # same buffer on CPU
        }

    def fill_batch(self, buffers, row_data, B, T):
        """Convert row_data (list of B lists of T+1 ints) to CPU tensors."""
        row_buffer = buffers["row_buffer"]
        for i, row in enumerate(row_data):
            row_buffer[i] = torch.tensor(row, dtype=torch.long)
        cpu_buffer = buffers["cpu_buffer"]
        cpu_inputs = cpu_buffer[:B * T].view(B, T)
        cpu_targets = cpu_buffer[B * T:].view(B, T)
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        return cpu_inputs, cpu_targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval on CPU."""
        from prepare import TOKENIZER_DIR
        import numpy as np
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return torch.from_numpy(np.load(path))
        # Fallback: legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        with open(path_pt, "rb") as f:
            return torch.load(f, map_location="cpu")
```

- [ ] **Step 2: Verify backend imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.cuda.backend import CudaBackend, CpuBackend; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add experiment/cuda/backend.py
git commit -m "Create experiment/cuda/backend.py

Merge CudaBackend and CpuBackend with new dataloader buffer
and token_bytes loading methods for backend-parameterized prepare.py."
```

---

### Task 5: Extract CUDA training loop to `experiment/cuda/training_loop.py`

**Files:**
- Create: `experiment/cuda/training_loop.py` (extracted from `train.py`)

Extract the current `train.py` into a `main()` function. All imports point to the new `experiment/` locations.

- [ ] **Step 1: Write `experiment/cuda/training_loop.py`**

```python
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
from prepare import Tokenizer, make_dataloader, evaluate_bpb

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"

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
DEVICE_BATCH_SIZE = 128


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

    config = build_model_config(DEPTH, vocab_size, ASPECT_RATIO, HEAD_DIM, WINDOW_PATTERN)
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
        for micro_step in range(grad_accum_steps):
            with autocast_ctx:
                loss = model(x, y)
            train_loss = loss.detach()
            loss = loss / grad_accum_steps
            loss.backward()
            x, y, epoch = next(train_loader)

        progress = min(total_training_time / TIME_BUDGET, 1.0)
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
            f"lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
            f"mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ",
            end="",
            flush=True,
        )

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
```

- [ ] **Step 2: Verify training_loop imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.cuda.training_loop import main; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add experiment/cuda/training_loop.py
git commit -m "Extract CUDA training loop to experiment/cuda/training_loop.py

All imports updated to use experiment.config and experiment.cuda.* modules.
Uses backend.synchronize(), backend.get_peak_memory_mb() instead of
direct torch.cuda calls. Schedule functions take explicit parameters."
```

---

### Task 6: Refactor `prepare.py` to be backend-parameterized

**Files:**
- Modify: `prepare.py`

Remove the unconditional `import torch` at the top. Add a `backend` parameter to `make_dataloader` and `evaluate_bpb`. The `backend` parameter handles tensor creation. Constants (`MAX_SEQ_LEN`, `TIME_BUDGET`, `EVAL_TOKENS`) are now imported from `experiment.config` and re-exported for backward compatibility.

- [ ] **Step 1: Update `prepare.py` imports and constants**

Remove `import torch` from the top-level imports. Import constants from `experiment.config`:

Replace lines 1-33 of prepare.py with:

```python
"""
One-time data preparation for autoresearch experiments.
Downloads data shards and trains a BPE tokenizer.

Usage:
    python prepare.py                  # full prep (download + tokenizer)
    python prepare.py --num-shards 8   # download only 8 shards (for testing)

Data and tokenizer are stored in ~/.cache/autoresearch/.
"""

import os
import sys
import time
import math
import argparse
import pickle
from multiprocessing import Pool

import requests
import pyarrow.parquet as pq
import rustbpe
import tiktoken

from experiment.config import MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS
```

Note: `MAX_SEQ_LEN`, `TIME_BUDGET`, `EVAL_TOKENS` are now imported (not defined here) but still available to importers of prepare.py.

- [ ] **Step 2: Update `train_tokenizer()` to avoid torch dependency**

The `train_tokenizer` function currently uses `torch.tensor` and `torch.save` for `token_bytes.pt`. Change it to save as numpy `.npy` instead, so prepare.py has no torch dependency. Each backend's `load_token_bytes()` loads the appropriate format.

In `train_tokenizer()`, replace the token_bytes section:

```python
    # Old:
    # token_bytes_tensor = torch.tensor(token_bytes_list, dtype=torch.int32)
    # torch.save(token_bytes_tensor, token_bytes_path)

    # New:
    import numpy as np
    token_bytes_path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
    # ... (update the exists check at the top of the function too)
    token_bytes_arr = np.array(token_bytes_list, dtype=np.int32)
    np.save(token_bytes_path, token_bytes_arr)
```

Also update `get_token_bytes` to accept no device parameter and just return the numpy array:

```python
def get_token_bytes():
    """Load token byte-lengths as a numpy array. Backends convert to their tensor type."""
    import numpy as np
    path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
    if os.path.exists(path):
        return np.load(path)
    # Fallback: load from legacy .pt format
    path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
    import torch
    with open(path_pt, "rb") as f:
        return torch.load(f, map_location="cpu").numpy()
```

- [ ] **Step 3: Update `make_dataloader` to accept backend parameter**

Change the signature to `make_dataloader(tokenizer, B, T, split, backend, buffer_size=1000)`. The `backend` parameter is required. The packing logic is identical to the current version — only the buffer allocation and tensor yield change.

The packing loop builds rows as plain Python list-of-lists (framework-agnostic), then calls `backend.fill_batch(buffers, row_data, B, T)` to convert to framework-native tensors. This keeps the packing logic shared while allowing CUDA to use its `pin_memory` + async copy optimization.

Replace the entire `make_dataloader` function (lines 276-337):

```python
def make_dataloader(tokenizer, B, T, split, backend, buffer_size=1000):
    """
    BOS-aligned dataloader with best-fit packing.
    Every row starts with BOS. Documents packed using best-fit to minimize cropping.
    When no document fits remaining space, crops shortest doc to fill exactly.
    100% utilization (no padding).
    """
    assert split in ["train", "val"]
    row_capacity = T + 1
    batches = _document_batches(split)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    buffers = backend.create_dataloader_buffers(B, T)

    while True:
        all_rows = []
        for row_idx in range(B):
            row = []
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row.extend(doc)
                    pos += len(doc)
                else:
                    # No doc fits — crop shortest to fill remaining
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row.extend(doc[:remaining])
                    pos += remaining
            all_rows.append(row)

        inputs, targets = backend.fill_batch(buffers, all_rows, B, T)
        yield inputs, targets, epoch
```

- [ ] **Step 4: Update `evaluate_bpb` to accept backend parameter**

Remove the `@torch.no_grad()` decorator — each training loop wraps the call appropriately (CUDA uses `with torch.no_grad(), autocast_ctx:`, MLX needs no equivalent). Use `.reshape(-1)` instead of `.view(-1)` since `.reshape` works on both PyTorch and MLX tensors.

Replace the `evaluate_bpb` function (lines 343-365):

```python
def evaluate_bpb(model, tokenizer, batch_size, backend):
    """
    Bits per byte (BPB): vocab size-independent evaluation metric.
    Sums per-token cross-entropy (in nats), sums target byte lengths,
    then converts nats/byte to bits/byte. Special tokens (byte length 0)
    are excluded from both sums.
    Uses fixed MAX_SEQ_LEN so results are comparable across configs.
    """
    token_bytes = backend.load_token_bytes()
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val", backend)
    steps = EVAL_TOKENS // (batch_size * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction='none').reshape(-1)
        y_flat = y.reshape(-1)
        nbytes = token_bytes[y_flat]
        mask = nbytes > 0
        total_nats += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()
    return total_nats / (math.log(2) * total_bytes)
```

- [ ] **Step 5: Update `train_tokenizer` completely**

In `train_tokenizer()`, make these specific changes:

1. Change `token_bytes_path` from `"token_bytes.pt"` to `"token_bytes.npy"` (line 144)
2. Update the exists check at the top to check for `"token_bytes.npy"` (line 146)
3. Replace `torch.tensor` + `torch.save` with `numpy` equivalents:

```python
    import numpy as np
    token_bytes_arr = np.array(token_bytes_list, dtype=np.int32)
    np.save(token_bytes_path, token_bytes_arr)
```

4. Remove `import numpy as np` from function body if already at top of file.

- [ ] **Step 6: Verify prepare.py imports without torch**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from prepare import Tokenizer, MAX_SEQ_LEN, TOKENIZER_DIR; print('OK')"`
Expected: `OK`

Note: The top-level `import torch` is removed. torch is only imported lazily inside `get_token_bytes()` fallback path.

- [ ] **Step 7: Commit**

```bash
git add prepare.py
git commit -m "Refactor prepare.py: remove unconditional torch import, add backend parameter

make_dataloader and evaluate_bpb now accept a backend parameter that
handles tensor creation. Constants imported from experiment.config.
Token bytes saved as numpy .npy (with .pt fallback for existing caches).
No framework-specific imports at module level."
```

---

### Task 7: Rewrite `train.py` as thin dispatcher

**Files:**
- Modify: `train.py` (complete rewrite)

- [ ] **Step 1: Rewrite `train.py`**

```python
"""
Autoresearch: detect platform and delegate to the appropriate training loop.
Usage: uv run train.py
"""

import os

def detect_platform():
    override = os.environ.get("AUTORESEARCH_BACKEND")
    if override:
        return override.lower()
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    try:
        import mlx.core
        return "mlx"
    except ImportError:
        pass
    return "cpu"

platform = detect_platform()
if platform in ("cuda", "cpu"):
    from experiment.cuda.training_loop import main
else:
    from experiment.mlx.training_loop import main

main()
```

- [ ] **Step 2: Verify dispatcher works**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from train import detect_platform; print(detect_platform())"`
Expected: `cuda` or `cpu` (depending on the machine)

- [ ] **Step 3: Commit**

```bash
git add train.py
git commit -m "Rewrite train.py as thin platform dispatcher

Detects CUDA > MLX > CPU. Supports AUTORESEARCH_BACKEND env override.
Delegates to experiment.cuda.training_loop or experiment.mlx.training_loop."
```

---

### Task 8: Move CUDA tests to `experiment/cuda/tests/` and update `test_prepare.py`

**Files:**
- Create: `experiment/cuda/tests/conftest.py` (from `tests/conftest.py`)
- Create: `experiment/cuda/tests/test_model.py` (from `tests/test_model.py`)
- Create: `experiment/cuda/tests/test_optimizer.py` (from `tests/test_optimizer.py`)
- Create: `experiment/cuda/tests/test_integration.py` (from `tests/test_integration.py`)
- Create: `experiment/cuda/tests/test_backend.py` (rewritten)
- Modify: `tests/test_prepare.py` (update for new backend-parameterized API, stays at project root since prepare.py is shared infrastructure)

- [ ] **Step 1: Move and update `conftest.py`**

Copy `tests/conftest.py` to `experiment/cuda/tests/conftest.py`. Update imports:

```python
# Replace:
# from models.gpt import (GPTConfig, norm, ...)
# from optimizers.muon_adamw import (MuonAdamW, ...)

# With:
from experiment.cuda.model import (
    GPTConfig, norm, has_ve, apply_rotary_emb,
    CausalSelfAttention, MLP, Block, GPT,
)
from experiment.cuda.optimizer import (
    MuonAdamW, adamw_step_fused, muon_step_fused, polar_express_coeffs,
)
from experiment.config import get_lr_multiplier, get_muon_momentum, get_weight_decay
```

Also update the schedule functions in conftest to use the shared config versions:

```python
# Replace the locally-defined schedule functions with:
from experiment.config import get_lr_multiplier, get_muon_momentum, get_weight_decay as _get_weight_decay

WEIGHT_DECAY = 0.2  # default for tests

def get_weight_decay_for_tests(progress):
    return _get_weight_decay(progress, WEIGHT_DECAY)
```

And update `_make_train_mod()` accordingly so `mod.get_weight_decay` calls the wrapper.

Remove the `PROJECT_ROOT` sys.path manipulation — no longer needed with proper package imports.

- [ ] **Step 2: Move test_model.py, test_optimizer.py, test_integration.py**

Copy these files to `experiment/cuda/tests/`. No import changes needed — they all use the `train_mod` fixture from conftest.py.

- [ ] **Step 3: Rewrite `test_backend.py`**

Create `experiment/cuda/tests/test_backend.py` that tests the actual backend protocol:

```python
"""Tests for the CUDA/CPU backend protocol."""

import pytest
import torch

from experiment.cuda.backend import CudaBackend, CpuBackend

HAS_CUDA = torch.cuda.is_available()


class TestCpuBackend:
    @pytest.fixture
    def backend(self):
        return CpuBackend()

    def test_device_is_cpu(self, backend):
        assert backend.device == torch.device("cpu")

    def test_dtype_is_float32(self, backend):
        assert backend.dtype == torch.float32

    def test_use_compile_is_false(self, backend):
        assert backend.use_compile is False

    def test_autocast_context(self, backend):
        ctx = backend.get_autocast_context()
        with ctx:
            a = torch.randn(2, 2)
            b = torch.randn(2, 2)
            c = a @ b
        assert c.shape == (2, 2)

    def test_attention_fn_is_none(self, backend):
        assert backend.get_attention_fn() is None

    def test_peak_flops_is_zero(self, backend):
        assert backend.get_peak_flops() == 0.0

    def test_synchronize_is_noop(self, backend):
        backend.synchronize()  # should not raise

    def test_seed(self, backend):
        backend.seed(42)  # should not raise

    def test_create_dataloader_buffers(self, backend):
        B, T = 4, 16
        buffers = backend.create_dataloader_buffers(B, T)
        assert "row_buffer" in buffers
        assert buffers["row_buffer"].shape == (B, T + 1)

    def test_fill_batch_shapes(self, backend):
        B, T = 2, 4
        buffers = backend.create_dataloader_buffers(B, T)
        # row_data: B lists of T+1 ints each
        row_data = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        inputs, targets = backend.fill_batch(buffers, row_data, B, T)
        assert inputs.shape == (B, T)
        assert targets.shape == (B, T)

    def test_fill_batch_values(self, backend):
        B, T = 2, 4
        buffers = backend.create_dataloader_buffers(B, T)
        row_data = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
        inputs, targets = backend.fill_batch(buffers, row_data, B, T)
        # inputs = row[:T], targets = row[1:T+1]
        assert inputs[0, 0].item() == 1
        assert targets[0, 0].item() == 2
        assert inputs[1, 0].item() == 6
        assert targets[1, 0].item() == 7


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
class TestCudaBackend:
    @pytest.fixture
    def backend(self):
        return CudaBackend()

    def test_device_is_cuda(self, backend):
        assert backend.device == torch.device("cuda")

    def test_dtype_is_bfloat16(self, backend):
        assert backend.dtype == torch.bfloat16

    def test_use_compile_is_true(self, backend):
        assert backend.use_compile is True

    def test_peak_flops_positive(self, backend):
        assert backend.get_peak_flops() > 0

    def test_create_dataloader_buffers(self, backend):
        B, T = 4, 16
        buffers = backend.create_dataloader_buffers(B, T)
        assert buffers["row_buffer"].shape == (B, T + 1)
        assert buffers["gpu_buffer"].device.type == "cuda"
```

- [ ] **Step 4: Update `tests/test_prepare.py` for new API**

`test_prepare.py` stays at the project root (since prepare.py is shared infrastructure, not CUDA-specific). Update it:

1. Import constants from `experiment.config` instead of `prepare` (they're re-exported, but be explicit):
   ```python
   from experiment.config import MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS
   ```

2. Update the `TestEvaluateBPB.test_evaluate_bpb_signature` test — `evaluate_bpb` now takes 4 parameters: `model, tokenizer, batch_size, backend`.

3. Update `TestDataLoader` tests — `make_dataloader` now requires a `backend` parameter. These tests can use `CpuBackend()` from `experiment.cuda.backend` to test the dataloader without requiring CUDA:
   ```python
   from experiment.cuda.backend import CpuBackend
   backend = CpuBackend()
   loader = make_dataloader(tokenizer, 2, 64, "val", backend)
   ```
   Remove the `pytest.skip("make_dataloader requires CUDA")` markers.

- [ ] **Step 5: Verify tests run**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/ tests/test_prepare.py -v --tb=short 2>&1 | tail -20`
Expected: All tests pass (skipping CUDA-specific tests if no GPU)

- [ ] **Step 6: Commit**

```bash
git add experiment/cuda/tests/ tests/test_prepare.py
git commit -m "Move CUDA tests to experiment/cuda/tests/, update test_prepare.py

Update imports to use experiment.cuda.* and experiment.config.
Rewrite test_backend.py to test actual backend protocol methods.
Update test_prepare.py for backend-parameterized make_dataloader/evaluate_bpb."
```

---

### Task 9: Port MLX model to `experiment/mlx/model.py`

**Files:**
- Create: `experiment/mlx/model.py` (from trevin-creator fork)

- [ ] **Step 1: Write `experiment/mlx/model.py`**

Port the MLX GPT model from the trevin-creator fork. Key changes:
- Import `GPTConfig` from `experiment.config` (remove local definition)
- Keep MLX-specific: `mlx.nn.Module` with `__call__`, `mlx.nn.RoPE`, `mx.fast.scaled_dot_product_attention`, explicit mask creation/caching

The file should contain: `norm`, `has_ve`, `create_additive_causal_mask`, `create_sliding_window_mask`, `CausalSelfAttention`, `MLP`, `Block`, `GPT` — all using MLX primitives.

Import at top:
```python
"""MLX GPT model for Apple Silicon."""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from experiment.config import GPTConfig
```

Keep the full model implementation from the fork (all classes: CausalSelfAttention, MLP, Block, GPT) with no local GPTConfig definition.

- [ ] **Step 2: Verify model imports (on Apple Silicon only)**

Run: `python -c "from experiment.mlx.model import GPT; print('OK')"`
Expected: `OK` (only on Apple Silicon with MLX installed)

- [ ] **Step 3: Commit**

```bash
git add experiment/mlx/model.py
git commit -m "Port MLX model to experiment/mlx/model.py

GPT model using mlx.nn.Module with RoPE, sliding window attention,
value embeddings, and softcap. GPTConfig imported from shared config."
```

---

### Task 10: Port MLX optimizer to `experiment/mlx/optimizer.py`

**Files:**
- Create: `experiment/mlx/optimizer.py` (from trevin-creator fork)

- [ ] **Step 1: Write `experiment/mlx/optimizer.py`**

Port the `AdamW` class from the trevin-creator fork's train.py. This is the custom per-parameter-group AdamW that operates in float32 with bf16 storage.

```python
"""MLX AdamW optimizer with per-parameter-group learning rates."""

import mlx.core as mx
from mlx.utils import tree_flatten


class AdamW:
    """Per-parameter-group AdamW optimizer for MLX."""

    def __init__(self, model, unembedding_lr, embedding_lr, matrix_lr,
                 weight_decay, adam_betas, scalar_lr):
        # ... (exact code from fork's AdamW class)
```

Copy the complete `AdamW` class including `__init__`, `_set_path_value`, `_step`, `update`, `set_lr_multiplier`, and `state` property.

- [ ] **Step 2: Commit**

```bash
git add experiment/mlx/optimizer.py
git commit -m "Port MLX AdamW optimizer to experiment/mlx/optimizer.py"
```

---

### Task 11: Create `experiment/mlx/backend.py`

**Files:**
- Create: `experiment/mlx/backend.py`

- [ ] **Step 1: Write `experiment/mlx/backend.py`**

```python
"""MLX backend implementation for Apple Silicon."""

import os

import mlx.core as mx
import numpy as np


class MLXBackend:
    """Apple Silicon MLX backend."""

    def __init__(self):
        self.peak_flops = 0.0  # MFU not yet calibrated for MLX

    def get_peak_flops(self) -> float:
        return self.peak_flops

    def get_peak_memory_mb(self) -> float:
        return mx.get_peak_memory() / 1024 / 1024

    def synchronize(self):
        mx.eval()  # Force evaluation of lazy graph

    def seed(self, seed: int):
        mx.random.seed(seed)

    def get_autocast_context(self):
        import contextlib
        return contextlib.nullcontext()

    def get_attention_fn(self):
        return None  # MLX uses mx.fast.scaled_dot_product_attention directly

    def create_dataloader_buffers(self, B, T):
        """MLX doesn't need pre-allocated buffers."""
        return None

    def fill_batch(self, buffers, row_data, B, T):
        """Create mx.array directly from row data."""
        row_array = mx.array(row_data, dtype=mx.int32)
        inputs = row_array[:, :-1]
        targets = row_array[:, 1:]
        return inputs, targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval."""
        from prepare import TOKENIZER_DIR
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return mx.array(np.load(path), dtype=mx.int32)
        # Fallback: load from legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        import torch
        with open(path_pt, "rb") as f:
            arr = torch.load(f, map_location="cpu").numpy()
        return mx.array(arr, dtype=mx.int32)
```

- [ ] **Step 2: Commit**

```bash
git add experiment/mlx/backend.py
git commit -m "Create MLX backend implementing the backend protocol

create_dataloader_buffers returns None (no pre-allocation needed).
fill_batch creates mx.array directly. load_token_bytes loads from numpy."
```

---

### Task 12: Port MLX training loop to `experiment/mlx/training_loop.py`

**Files:**
- Create: `experiment/mlx/training_loop.py` (from trevin-creator fork)

- [ ] **Step 1: Write `experiment/mlx/training_loop.py`**

Port the training loop from the trevin-creator fork into a `main()` function. Key changes from the fork:
- Import `GPTConfig` and schedules from `experiment.config`
- Import model from `experiment.mlx.model`
- Import optimizer from `experiment.mlx.optimizer`
- Import backend from `experiment.mlx.backend`
- Use `make_dataloader` and `evaluate_bpb` from `prepare` with `backend` parameter
- Use `build_model_config` from `experiment.config`

The training loop uses `nn.value_and_grad()` / `mx.eval()` paradigm (not backward/step). Per-backend hyperparameter overrides (`TOTAL_BATCH_SIZE = 2**16`, `DEPTH = 4`, `DEVICE_BATCH_SIZE = 16`) live here.

```python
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
FINAL_EVAL_BATCH_SIZE = 256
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
```

- [ ] **Step 2: Commit**

```bash
git add experiment/mlx/training_loop.py
git commit -m "Port MLX training loop to experiment/mlx/training_loop.py

Uses nn.value_and_grad/mx.eval paradigm. Imports shared config/schedules.
MLX-specific defaults: TOTAL_BATCH_SIZE=2^16, DEPTH=4, DEVICE_BATCH_SIZE=16."
```

---

### Task 13: Write MLX tests

**Files:**
- Create: `experiment/mlx/tests/test_model.py`
- Create: `experiment/mlx/tests/test_integration.py`

These tests verify the MLX model conforms to the shared GPTConfig contract. They will only run on Apple Silicon with MLX installed.

- [ ] **Step 1: Write `experiment/mlx/tests/test_model.py`**

```python
"""Tests for MLX GPT model conformance to shared GPTConfig contract."""

import pytest

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")


@pytest.fixture
def tiny_config():
    from experiment.config import GPTConfig
    return GPTConfig(
        sequence_len=64, vocab_size=256, n_layer=2,
        n_head=2, n_kv_head=2, n_embd=64, window_pattern="SL",
    )


@pytest.fixture
def tiny_model(tiny_config):
    from experiment.mlx.model import GPT
    model = GPT(tiny_config)
    model.init_weights()
    mx.eval(model.parameters())
    return model


class TestMLXModel:
    def test_forward_logits_shape(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.shape == (B, T, tiny_config.vocab_size)

    def test_forward_loss_scalar(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        targets = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets)
        assert loss.shape == ()

    def test_forward_loss_reduction_none(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        targets = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets, reduction="none")
        assert loss.shape == (B, T)

    def test_softcap_applied(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert float(mx.max(logits).item()) <= 15.0 + 1e-5
        assert float(mx.min(logits).item()) >= -15.0 - 1e-5

    def test_logits_are_float32(self, tiny_model, tiny_config):
        B, T = 1, 8
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.dtype == mx.float32

    def test_window_sizes(self, tiny_model, tiny_config):
        assert len(tiny_model.window_sizes) == tiny_config.n_layer
        assert tiny_model.window_sizes[-1] == tiny_config.sequence_len
```

- [ ] **Step 2: Write `experiment/mlx/tests/test_integration.py`**

```python
"""Integration tests for MLX training pipeline."""

import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")


class TestMLXTrainingStep:
    def test_forward_backward_no_error(self):
        from experiment.config import GPTConfig
        from experiment.mlx.model import GPT

        config = GPTConfig(
            sequence_len=32, vocab_size=64, n_layer=2,
            n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL",
        )
        model = GPT(config)
        model.init_weights()
        mx.eval(model.parameters())

        B, T = 2, 16
        mx.random.seed(42)
        idx = mx.random.randint(0, config.vocab_size, (B, T))
        targets = mx.random.randint(0, config.vocab_size, (B, T))

        loss_grad_fn = nn.value_and_grad(model, lambda m, x, y: m(x, targets=y))
        loss, grads = loss_grad_fn(model, idx, targets)
        mx.eval(loss, grads)

        assert loss.shape == ()
        assert float(loss.item()) > 0

    def test_training_reduces_loss(self):
        from experiment.config import GPTConfig
        from experiment.mlx.model import GPT
        from experiment.mlx.optimizer import AdamW

        config = GPTConfig(
            sequence_len=32, vocab_size=64, n_layer=2,
            n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL",
        )
        model = GPT(config)
        model.init_weights()
        mx.eval(model.parameters())

        optimizer = AdamW(
            model, unembedding_lr=0.001, embedding_lr=0.01,
            matrix_lr=0.01, weight_decay=0.0, adam_betas=(0.9, 0.999),
            scalar_lr=0.01,
        )

        mx.random.seed(42)
        B, T = 4, 16
        idx = mx.random.randint(0, config.vocab_size, (B, T))
        targets = idx  # learn identity

        loss_grad_fn = nn.value_and_grad(model, lambda m, x, y: m(x, targets=y))

        losses = []
        for _ in range(10):
            loss, grads = loss_grad_fn(model, idx, targets)
            mx.eval(loss, grads)
            losses.append(float(loss.item()))
            optimizer.update(model, grads)
            mx.eval(model.parameters(), *optimizer.state)

        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
```

- [ ] **Step 3: Run MLX tests (Apple Silicon only)**

Run: `python -m pytest experiment/mlx/tests/ -v --tb=short`
Expected: All pass on Apple Silicon, all skip otherwise

- [ ] **Step 4: Commit**

```bash
git add experiment/mlx/tests/
git commit -m "Add MLX tests: model conformance and integration

test_model.py verifies GPTConfig contract compliance (shapes, softcap,
value embeddings). test_integration.py verifies forward/backward and
training step reduces loss."
```

---

### Task 14: Delete old directories

**Files:**
- Delete: `backends/` (entire directory)
- Delete: `models/` (entire directory)
- Delete: `optimizers/` (entire directory)
- Delete: `tests/conftest.py`, `tests/test_backends.py`, `tests/test_model.py`, `tests/test_optimizer.py`, `tests/test_integration.py`
- Keep: `tests/test_prepare.py` (shared infrastructure tests)

- [ ] **Step 1: Verify all new tests pass first**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/ tests/test_prepare.py -v --tb=short`
Expected: All pass

- [ ] **Step 2: Delete old directories and migrated test files**

```bash
git rm -r backends/ models/ optimizers/
git rm tests/conftest.py tests/test_backends.py tests/test_model.py tests/test_optimizer.py tests/test_integration.py
```

Note: `tests/test_prepare.py` is kept — it tests shared prepare.py infrastructure.

- [ ] **Step 3: Verify no dangling imports**

Run: `cd /Users/yianni/Projects/autoresearch && python -c "from experiment.cuda.training_loop import main; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Run tests one final time**

Run: `python -m pytest experiment/ tests/ -v --tb=short`
Expected: All pass

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "Delete old backends/, models/, optimizers/ directories and migrated test files

All code migrated to experiment/cuda/ and experiment/mlx/.
tests/test_prepare.py retained for shared infrastructure tests."
```

---

### Task 15: Update `program.md` for single-directory agent constraint

**Files:**
- Modify: `program.md`

- [ ] **Step 1: Update program.md**

Update the "What you CAN do" section to reflect the new directory structure. The agent now modifies files within its backend directory (e.g., `experiment/cuda/`) instead of just `train.py`.

Key changes:
- "Modify `train.py`" → "Modify files in `experiment/cuda/` (or `experiment/mlx/` for Apple Silicon)"
- The training loop is now in `experiment/cuda/training_loop.py`
- Model is in `experiment/cuda/model.py`
- Shared config (GPTConfig, schedules) is in `experiment/config.py`
- `prepare.py` is still read-only

- [ ] **Step 2: Commit**

```bash
git add program.md
git commit -m "Update program.md for single-directory agent constraint

Agent now edits experiment/cuda/ (or experiment/mlx/) instead of train.py.
Shared config in experiment/config.py is read-only like prepare.py."
```

---

## Summary of Migration Order

| Task | Description | Dependencies |
|------|-------------|-------------|
| 1 | Create directory structure + `experiment/config.py` | None |
| 2 | Move CUDA model | Task 1 |
| 3 | Move CUDA optimizer | Task 1 |
| 4 | Create CUDA backend | Task 1 |
| 5 | Extract CUDA training loop | Tasks 2, 3, 4 |
| 6 | Refactor prepare.py | Tasks 1, 4 |
| 7 | Rewrite train.py dispatcher | Tasks 5, 6 |
| 8 | Move CUDA tests | Tasks 2, 3, 4, 5, 6 |
| 9 | Port MLX model | Task 1 |
| 10 | Port MLX optimizer | Task 1 |
| 11 | Create MLX backend | Task 1 |
| 12 | Port MLX training loop | Tasks 6, 9, 10, 11 |
| 13 | Write MLX tests | Tasks 9, 10, 11 |
| 14 | Delete old directories | Tasks 7, 8, 12, 13 |
| 15 | Update program.md | Task 14 |

Tasks 2-4 can run in parallel. Tasks 9-11 can run in parallel.
