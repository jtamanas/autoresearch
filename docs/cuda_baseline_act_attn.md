# CUDA Baseline — ACT + AttnRes (Mixture of Residuals)

**Branch:** `act-attn` (uncommitted working tree changes)
**Date:** 2026-03-24
**Hardware:** NVIDIA H100 80GB HBM3 (RunPod, $2.69/hr)

## Architecture

Single shared block with Adaptive Computation Time (ACT):
- 1 shared `Block` (attention + MLP) iterated up to `max_steps` times
- `AttnRes`: selective depth-wise attention over computational history (query over all prior states)
- ACT halting: per-token sigmoid halt probability with ponder cost penalty
- No value embeddings, no sliding window (full causal attention)
- Flash Attention 3

## Configuration

| Parameter | Value |
|---|---|
| Backend | CUDA (`experiment/cuda/`) |
| Depth | 8 (aspect ratio, sets model dim) |
| Model dim | 512 |
| Heads | 4 (head_dim=128) |
| Parameters | 11.8M |
| Sequence length | 2048 |
| Device batch size | 32 |
| Total batch size | 524,288 (2^19) |
| Grad accum steps | 8 |
| Time budget | 300s |
| Vocab size | 8,192 |
| ACT max steps | 8 |
| Tau max | 0.01 |

### Hyperparameters

| Parameter | Value |
|---|---|
| Aspect ratio | 64 |
| Head dim | 128 |
| Embedding LR | 0.6 |
| Unembedding LR | 0.004 |
| Matrix LR | 0.04 |
| Scalar LR | 0.5 |
| Weight decay | 0.2 |
| Adam betas | (0.8, 0.95) |
| Warmup ratio | 0.0 |
| Warmdown ratio | 0.5 |

### ACT-Specific Config

| Parameter | Value |
|---|---|
| W_halt bias init | -3.0 |
| W_halt weight init | zeros |
| AttnRes W_q init | zeros |
| Tau schedule | 0→0.1: off, 0.1→0.5: linear ramp to tau_max, 0.5→1.0: hold |

## Results

| Metric | Value |
|---|---|
| **val_bpb** | **1.442117** |
| Training time | 301.0s |
| Total time (incl. compile + eval) | 393.7s |
| Steps completed | 182 |
| Tokens processed | 95.4M |
| Throughput | ~368K tok/sec |
| MFU | 8.00% |
| Peak VRAM | 35,665 MB |
| ACT avg steps | **1.0 / 8** |

## Training Curve

```
step 000  loss 9.01  steps 1.0/8  lrm 1.00
step 020  loss 5.66  steps 1.0/8  lrm 1.00
step 050  loss 4.97  steps 1.0/8  lrm 1.00
step 075  loss 4.62  steps 1.0/8  lrm 1.00  (warmdown begins ~step 91)
step 100  loss 4.37  steps 1.0/8  lrm 0.77
step 125  loss 4.22  steps 1.0/8  lrm 0.52
step 150  loss 4.15  steps 1.0/8  lrm 0.27
step 182  loss 4.10  steps 1.0/8  lrm 0.00
```

## Key Issues

### 1. ACT never engages beyond 1 step
The model used exactly 1.0 steps throughout training — the halt gate learned to halt immediately at every position on every iteration. The W_halt bias of -3.0 (sigmoid(-3) ≈ 0.05) was intended to encourage deeper computation early on, but the gradient signal apparently reinforces early halting. The model converges to a "skip the loop" regime and never explores deeper computation.

### 2. High VRAM despite few parameters
35.7 GB for an 11.8M param model vs 11.7 GB for the 50.3M baseline. `torch.compile` unrolls all 8 ACT iterations regardless of actual halting, and `state_history` (a list of tensors passed to `torch.stack`) creates large activation buffers.

### 3. Low MFU / throughput
8% MFU vs 17% baseline. Contributing factors:
- ACT loop overhead (8 iterations of shared block even though only 1 is "used")
- `get_tau` branches on `progress` float values, causing torch.compile recompilations
- AttnRes `torch.stack` + softmax over history is not fusion-friendly

### 4. 2.3x fewer tokens processed
368K tok/sec vs 710K means the model sees far less data in the same time budget, compounding the quality gap.

## Comparison vs Master Baseline

| Metric | Master | ACT-AttnRes | Ratio |
|---|---|---|---|
| val_bpb | 1.060 | 1.442 | 1.36x worse |
| Parameters | 50.3M | 11.8M | 0.23x |
| Tokens seen | 220.7M | 95.4M | 0.43x |
| Throughput | 710K/s | 368K/s | 0.52x |
| Peak VRAM | 11.7 GB | 35.7 GB | 3.05x |

The gap is partly explained by the parameter count difference (4.3x fewer params) and token throughput difference (2.3x fewer tokens). However, the ACT mechanism not engaging at all means the model is effectively a 1-layer transformer — the core hypothesis (adaptive depth) is not being tested.

## Next Steps to Investigate

- **Halt gate initialization**: bias of -3.0 may be too aggressive. Try 0.0 or +1.0 to encourage more steps initially.
- **Tau schedule**: current schedule may be too conservative. Try earlier / steeper ramp, or start with a small non-zero tau.
- **Forced minimum steps**: guarantee at least K=2 or K=4 steps before halting is allowed.
- **torch.compile recompilations**: make `get_tau` return a tensor to avoid guard-based recompilation on float values.
- **VRAM**: investigate gradient checkpointing or not unrolling unused ACT steps.
