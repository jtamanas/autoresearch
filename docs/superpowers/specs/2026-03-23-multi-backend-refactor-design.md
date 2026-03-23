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
def detect_platform():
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

- **`GPTConfig` dataclass**: sequence_len, vocab_size, n_layer, n_head, n_kv_head, n_embd, window_pattern.
- **`build_model_config(depth, vocab_size)`**: Computes model dimensions from depth and aspect ratio.
- **Hyperparameter defaults**: ASPECT_RATIO, HEAD_DIM, TOTAL_BATCH_SIZE, learning rates, WARMUP_RATIO, WARMDOWN_RATIO, etc.
- **Schedule functions**: `get_lr_multiplier(progress)`, `get_muon_momentum(step)`, `get_weight_decay(progress, base_wd)`.

Each backend's `training_loop.py` imports these and may override defaults (e.g., MLX uses smaller TOTAL_BATCH_SIZE and DEPTH).

### `prepare.py` — Backend-Aware Data and Eval

The existing prepare.py gains a backend parameter on two key functions:

**`make_dataloader(tokenizer, B, T, split, backend, buffer_size=1000)`**

The document packing logic (BOS-aligned best-fit) stays unchanged. The backend handles tensor creation:

```python
# Backend protocol for data:
backend.create_batch_tensors(row_buffer, B, T) -> (inputs, targets)
```

For CUDA, this uses pin_memory + async GPU copy. For MLX, this creates `mx.array` directly.

**`evaluate_bpb(model, tokenizer, batch_size, backend)`**

The BPB math stays identical. The backend provides:

```python
backend.load_token_bytes() -> tensor  # framework-native tensor
```

The evaluation loop calls `model(x, y, reduction='none')` which both backends' models implement.

Data download, tokenizer training, and the `Tokenizer` class remain framework-agnostic (no changes needed).

### Backend Protocol

Each backend exposes:

| Method | Purpose |
|---|---|
| `create_batch_tensors(row_buffer, B, T)` | Create (inputs, targets) tensors from packed rows |
| `load_token_bytes()` | Load token byte-length tensor for BPB eval |
| `synchronize()` | Wait for async operations (CUDA sync / no-op for MLX) |
| `get_peak_memory_mb()` | Peak memory usage |
| `seed(seed)` | Set random seed |
| `get_peak_flops()` | Theoretical peak FLOPs (for MFU calculation) |
| `get_autocast_context()` | Mixed precision context (autocast / nullcontext) |
| `get_attention_fn()` | Attention implementation (FA3 / None) |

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

Tests migrate from top-level `tests/` into `experiment/cuda/tests/`. The existing test_model.py, test_optimizer.py, test_backend.py, test_integration.py, and conftest.py move there with import paths updated.

MLX tests start with `test_integration.py` covering basic forward pass and training step.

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

## Migration Path

1. Create new directory structure.
2. Move existing code into `experiment/cuda/` with updated imports.
3. Port MLX code from trevin-creator fork into `experiment/mlx/`.
4. Refactor `prepare.py` to accept backend parameter.
5. Extract shared config into `experiment/config.py`.
6. Create thin `train.py` dispatcher.
7. Update tests with new import paths.
8. Delete old `backends/`, `models/`, `optimizers/`, `tests/` directories.
9. Verify all CUDA tests pass.
10. Verify MLX integration test passes (requires Apple Silicon).
