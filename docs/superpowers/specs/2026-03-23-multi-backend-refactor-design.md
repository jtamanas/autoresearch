# Multi-Backend Refactor Design

Refactor autoresearch to support both CUDA (H100/PyTorch) and MLX (Apple Silicon) backends with maximum shared machinery.

## Context

The original autoresearch is a single-GPU PyTorch training framework for autonomous AI research loops. An MLX port exists ([trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx)) that replaces PyTorch with MLX for Apple Silicon. The two implementations share nearly identical model architectures but differ in framework primitives, optimizer strategy (MuonAdamW vs AdamW-only), and training paradigms (imperative backward/step vs functional value_and_grad/eval).

This refactor unifies both under a single repository with shared configuration and infrastructure, while keeping framework-specific implementations independent.

## Design Principles

1. **Single-directory agent constraint.** The original repo's "single file to modify" philosophy becomes "single directory to modify." Each platform's agent edits only its experiment subdirectory.
2. **Shared config as contract.** `GPTConfig`, hyperparameter defaults, and LR/momentum/weight-decay schedules live in shared space. Both backends conform to this contract, providing lightweight enforcement that the two stay aligned.
3. **Backend parameter for prepare.py.** The dataloader and evaluation functions accept a backend parameter that handles framework-specific tensor creation. The packing logic and BPB math stay identical across platforms.
4. **Accepted duplication.** Model and optimizer implementations are duplicated per backend. This is intentional — the frameworks are different enough that forcing a single abstraction would fight the agent's ability to experiment freely.

## Directory Structure

```
autoresearch/
├── train.py                      # entry point: detect platform, delegate
├── prepare.py                    # data, tokenizer, dataloader, eval (backend param)
├── program.md                    # agent instructions
├── experiment/
│   ├── config.py                 # GPTConfig, hyperparameter defaults, schedules
│   ├── cuda/
│   │   ├── __init__.py
│   │   ├── model.py              # PyTorch GPT
│   │   ├── optimizer.py          # MuonAdamW
│   │   ├── backend.py            # CudaBackend + CpuBackend
│   │   ├── training_loop.py      # CUDA training loop
│   │   └── tests/
│   │       ├── __init__.py
│   │       ├── conftest.py
│   │       ├── test_model.py
│   │       ├── test_optimizer.py
│   │       ├── test_backend.py
│   │       └── test_integration.py
│   └── mlx/
│       ├── __init__.py
│       ├── model.py              # MLX GPT
│       ├── optimizer.py          # MLX AdamW
│       ├── backend.py            # MLXBackend
│       ├── training_loop.py      # MLX training loop
│       └── tests/
│           ├── __init__.py
│           └── test_integration.py
```

Old `backends/`, `models/`, `optimizers/`, `tests/` directories are deleted after migration.

## Component Details

### `train.py` — Entry Point

Thin dispatcher that detects the platform and delegates:

```python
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

### `experiment/config.py` — Shared Contract

Contains everything both backends must agree on:

- **Fixed constants** (moved from prepare.py): `MAX_SEQ_LEN`, `TIME_BUDGET`, `EVAL_TOKENS`. These drive model config, training loop termination, and eval. prepare.py imports them from here.
- **`GPTConfig` dataclass**: sequence_len, vocab_size, n_layer, n_head, n_kv_head, n_embd, window_pattern.
- **`build_model_config(depth, vocab_size)`**: Computes model dimensions from depth and aspect ratio. Takes vocab_size as explicit parameter (loaded from tokenizer at runtime by each training loop).
- **Hyperparameter defaults**: ASPECT_RATIO, HEAD_DIM, TOTAL_BATCH_SIZE, learning rates, WARMUP_RATIO, WARMDOWN_RATIO, etc. Per-backend overrides (e.g., MLX uses smaller TOTAL_BATCH_SIZE, DEPTH, DEVICE_BATCH_SIZE) live in each `training_loop.py`.
- **Schedule functions**: `get_lr_multiplier(progress)`, `get_muon_momentum(step)`, `get_weight_decay(progress, base_wd)`. Note: `get_weight_decay` takes `base_wd` explicitly (pure function, no closure over globals).

### `prepare.py` — Backend-Aware Data and Eval

**Critical: no unconditional framework imports.** The current prepare.py has `import torch` at the top level, which would fail on MLX-only machines. All framework imports (torch, mlx) must be lazy — either inside the backend implementations or inside functions guarded by the backend parameter. The top-level prepare.py imports only stdlib + pure-Python packages (os, math, pickle, requests, pyarrow, rustbpe, tiktoken).

The existing prepare.py gains a backend parameter on two key functions:

**`make_dataloader(tokenizer, B, T, split, backend, buffer_size=1000)`**

The document packing logic (BOS-aligned best-fit) stays unchanged. The backend handles tensor lifecycle via two methods:

```python
# Called once at dataloader init — creates persistent, reusable buffers.
# For CUDA: pre-allocates pin_memory CPU buffer + device GPU buffer.
# For MLX: can return None (no pre-allocation needed).
buffers = backend.create_dataloader_buffers(B, T)

# Called per batch — fills buffers from packed row data, returns (inputs, targets).
# For CUDA: copies into pinned CPU buffer, async-copies to GPU, returns GPU views.
# For MLX: creates mx.array directly from row data, ignores buffers.
inputs, targets = backend.fill_batch(buffers, row_buffer, B, T)
```

This two-phase approach preserves CUDA's pre-allocated pin_memory + async copy performance while allowing MLX to use its simpler allocation model.

**`evaluate_bpb(model, tokenizer, batch_size, backend)`**

The BPB math stays identical. The backend provides:

```python
backend.load_token_bytes() -> tensor  # framework-native tensor
```

The token_bytes file path is derived from the shared `TOKENIZER_DIR` constant (already in prepare.py). Each backend knows how to load it: CUDA uses `torch.load`, MLX uses `numpy.load` + `mx.array`.

The evaluation loop calls `model(x, y, reduction='none')` which both backends' models implement.

Data download, tokenizer training, and the `Tokenizer` class remain framework-agnostic (no changes needed).

### Backend Protocol

Each backend exposes:

| Method / Property | Purpose |
|---|---|
| `create_dataloader_buffers(B, T)` | One-time allocation of persistent batch buffers (or None) |
| `fill_batch(buffers, row_buffer, B, T)` | Fill buffers from packed rows, return (inputs, targets) |
| `load_token_bytes()` | Load token byte-length tensor for BPB eval |
| `synchronize()` | Wait for async operations (CUDA sync / no-op for MLX) |
| `get_peak_memory_mb()` | Peak memory usage |
| `seed(seed)` | Set random seed |
| `get_peak_flops()` | Theoretical peak FLOPs (for MFU calculation) |
| `get_autocast_context()` | Mixed precision context (autocast / nullcontext) |
| `get_attention_fn()` | Attention implementation (FA3 / None) |

Properties like `device`, `dtype`, and `use_compile` are backend-internal. Each `training_loop.py` accesses them from its own backend directly — they are not part of the cross-backend protocol because MLX has no `torch.device` equivalent and does not use `torch.compile`.

CUDA and CPU backends are consolidated into `experiment/cuda/backend.py`. MLX backend lives in `experiment/mlx/backend.py`.

### `experiment/cuda/` — PyTorch Implementation

**`model.py`**: Current `models/gpt.py` moved here. Imports `GPTConfig` from `experiment.config`. Keeps PyTorch-specific: manual RoPE computation, FA3/SDPA attention dispatch, `torch.compile` support, `nn.Module` with `forward()`.

**`optimizer.py`**: Current `optimizers/muon_adamw.py` moved here. MuonAdamW with polar express orthogonalization, torch.compile'd fused steps.

**`backend.py`**: Current `backends/cuda_backend.py` and `backends/cpu_backend.py` merged here, plus new `create_batch_tensors` and `load_token_bytes` methods extracted from prepare.py's current CUDA-specific code.

**`training_loop.py`**: Current train.py's training loop extracted into a `main()` function. Imports config/schedules from `experiment.config`, model from `experiment.cuda.model`, optimizer from `experiment.cuda.optimizer`, backend from `experiment.cuda.backend`. Uses `loss.backward()` / `optimizer.step()` / `model.zero_grad()` paradigm.

### `experiment/mlx/` — MLX Implementation

**`model.py`**: From trevin-creator/autoresearch-mlx's GPT class. Uses `mlx.nn.Module` with `__call__`, `mlx.nn.RoPE`, `mx.fast.scaled_dot_product_attention` with explicit masks.

**`optimizer.py`**: From trevin-creator's AdamW class. Custom per-parameter-group AdamW in float32 with bf16 storage. Muon port is future work.

**`backend.py`**: New MLXBackend implementing the backend protocol. `create_batch_tensors` creates `mx.array`, `load_token_bytes` loads from numpy, `get_peak_memory_mb` uses `mx.get_peak_memory()`, etc.

**`training_loop.py`**: From trevin-creator's training loop extracted into `main()`. Uses `nn.value_and_grad()` / `mx.eval()` paradigm. Imports shared config/schedules.

### Tests

Tests migrate from top-level `tests/` into `experiment/cuda/tests/`. The existing test_model.py, test_optimizer.py, test_integration.py, and conftest.py move there with import paths updated. test_backend.py needs updating — the current version has stale skip markers and tests an older API; update to test the actual backend protocol.

MLX tests include:
- `test_model.py` — verifies MLX model conforms to GPTConfig semantics (output shapes, softcap behavior, value embeddings).
- `test_integration.py` — end-to-end forward pass and training step.

This ensures the MLX model actually conforms to the shared config contract, not just that it runs.

## What Stays Identical vs. Diverges

| Shared | Per-backend |
|---|---|
| GPTConfig dataclass | Model implementation |
| Hyperparameter defaults | Optimizer (MuonAdamW vs AdamW) |
| LR/momentum/WD schedules | Attention mechanism |
| build_model_config() | RoPE implementation |
| Dataloader packing logic | Training step paradigm |
| BPB evaluation math | Tensor creation and memory management |
| Tokenizer | torch.compile / backend-specific tuning |

## Platform Detection

`train.py`'s `detect_platform()` checks CUDA first, then MLX, then falls back to CPU. Priority: CUDA > MLX > CPU. An `AUTORESEARCH_BACKEND` environment variable override is supported for machines with both frameworks installed (e.g., `AUTORESEARCH_BACKEND=mlx`).

## Migration Path

Order matters — each step must leave the codebase functional.

1. Create new directory structure (`experiment/`, `experiment/cuda/`, `experiment/mlx/`, test dirs).
2. Extract shared config into `experiment/config.py` (GPTConfig, constants, schedules). prepare.py imports constants from here.
3. Move existing CUDA code into `experiment/cuda/` with updated imports (model.py, optimizer.py, backend.py).
4. Extract CUDA training loop from current `train.py` into `experiment/cuda/training_loop.py`.
5. Refactor `prepare.py`: remove unconditional `import torch`, add backend parameter to `make_dataloader` and `evaluate_bpb`.
6. Create thin `train.py` dispatcher.
7. Move tests into `experiment/cuda/tests/` with updated imports and fix stale test_backend.py.
8. Verify all CUDA tests pass.
9. Port MLX code from trevin-creator fork into `experiment/mlx/` (model.py, optimizer.py, backend.py, training_loop.py).
10. Write MLX tests (test_model.py, test_integration.py).
11. Delete old `backends/`, `models/`, `optimizers/`, `tests/` directories.
12. Verify MLX integration test passes (requires Apple Silicon).
13. Update `program.md` to reflect single-directory agent constraint.
