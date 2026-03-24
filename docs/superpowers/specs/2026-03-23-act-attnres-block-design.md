# Dense Attention-Routed Block: ACT + AttnRes Design Spec

## Overview

Replace the standard fixed-depth Transformer block stack with a single weight-shared block unrolled K times, governed by two dynamic mechanisms:

- **AttnRes (Attention Residuals):** Depth-wise softmax attention over prior step outputs replaces fixed skip connections. Each step selectively reads from its computational history rather than accumulating a noisy sum.
- **ACT (Adaptive Computation Time):** A learned halting probability per token allows early exit from the loop, dynamically scaling compute per token.

The architecture creates a recurrent "closed circuit" reasoning loop. Weights are shared across all K steps, so parameter count is constant regardless of depth. Simple tokens exit early; complex tokens use the full budget.

## Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| What the ACT+AttnRes block replaces | Entire Block (attn + MLP) | Each unrolled step is a full transformer layer |
| Causal self-attention placement | Inside each loop step | Required for cross-token communication; critical if targeting single mega-block (option C) |
| K (max unrolled steps) | Configurable, default 8 | Start moderate, scale up later. ACT halting keeps avg compute reasonable |
| Ponder cost schedule | τ warm-up: 0→10% off, 10→50% ramp, 50→100% hold | Let representations form before pressuring early exit |
| Ponder cost formulation | L_ponder = Σ(p_k * k) with remainder-aware clamping | Cumulative clamp prevents probability overflow; final step takes remainder |
| KV cache | Shared across steps | Small models + big VRAM; mixes sequence and depth memory |
| AttnRes dimensionality | Full n_embd (option C) | Cheap at K=8 (attention over 8 vectors, not thousands) |
| AttnRes W_q init | Zero (Kimi approach) | Uniform attention at start, learns selectivity over training |
| W_halt bias init | -3.0 | sigmoid(-3) ≈ 0.05 → model starts using all steps |
| Target backend | CUDA first | Iterate fast, port to MLX later |
| Implementation approach | Modular (Approach 2) | AttnRes + ACTLoop as separate modules wrapping existing Block |

## Module Structure

### AttnRes(nn.Module)

Selective depth-wise attention over computational history.

**Parameters:**
- `W_q`: Linear(n_embd, n_embd, bias=False) — zero-init

**Forward signature:** `forward(h_prev: [B,T,D], state_history: list[[B,T,D]]) → x_k: [B,T,D]`

**Logic:**
1. `q = W_q(h_prev)` — query from previous step's output
2. `keys = stack(state_history)` — [K_so_far, B, T, D]
3. `scores = (q * RMSNorm(keys)).sum(dim=-1)` — dot product in full embedding space
4. `alpha = softmax(scores, dim=0)` — attention weights over depth
5. `x_k = (alpha * keys).sum(dim=0)` — weighted sum of **raw (un-normed)** states

Keys are RMSNorm'd for scoring but raw states are used for the weighted sum, preserving magnitude information while stabilizing attention computation.

At step k=1, only h_0 exists → softmax gives α=1.0 → pass-through (correct).

### ACTLoop(nn.Module)

Manages the unrolled loop, halting probabilities, and state accumulation.

**Parameters:**
- `attn_res`: AttnRes
- `block`: Block (single shared CausalSelfAttention + MLP)
- `W_halt`: Linear(n_embd, 1, bias=True) — bias init to -3.0

**Forward signature:** `forward(h_0, idx, cos_sin, window_size) → (H_final, ponder_cost, expected_steps)`

**Logic:**
```
cumulative_halt = 0.0
ponder_cost = 0.0
H_final = 0.0
state_history = [h_0]

for k in 1..K:
    # 1. AttnRes: selective read from depth history
    x_k = attn_res(state_history[-1], state_history)

    # 2. Shared Block: CausalSelfAttention + MLP
    h_k = block(x_k, ve=None, cos_sin, window_size)
    state_history.append(h_k)

    # 3. Halting probability
    raw_p_k = sigmoid(W_halt(h_k))  # [B, T, 1]

    # 4. Remainder-safe clamping
    if k == K:
        p_k = 1.0 - cumulative_halt  # force remainder
    else:
        p_k = clamp(raw_p_k, max=1.0 - cumulative_halt)

    cumulative_halt += p_k
    ponder_cost += p_k * k
    H_final += p_k * h_k

    # Inference early exit
    if not training and (cumulative_halt >= 1.0).all():
        break

expected_steps = ponder_cost.mean()  # Σ(p_k * k) averaged over batch — the actual avg steps used
ponder_cost_scalar = ponder_cost.mean()
return H_final, ponder_cost_scalar, expected_steps
```

**Note on observability:** `cumulative_halt` is always exactly 1.0 after training (final step forces remainder), so it's useless for logging. Instead, `expected_steps = mean(Σ p_k * k)` gives the true average computation depth — e.g., 3.2 means the model uses ~3.2 steps on average. This is the metric to log.

**Training:** Always runs all K steps. Post-halt steps get p_k=0 from the clamp → zero contribution to H_final and gradients. Full static graph for BPTT.

**Inference:** Breaks early when all tokens halted. Dense architecture (no async routing) enables clean early exit.

### GPT (modified)

**Removed:** `resid_lambdas`, `x0_lambdas`, `value_embeds`, `window_sizes` list, `transformer.h` ModuleList.

**Added:** `act_loop: ACTLoop`

**Forward signature:** `forward(idx, targets=None, reduction="mean", progress=0.0) → loss or logits`

**Logic:**
```
x = wte(idx)
h_0 = RMSNorm(x)
window_size = (sequence_len, 0)  # single window for shared block

H_final, ponder_cost, expected_steps = act_loop(h_0, idx, cos_sin, window_size)
x = RMSNorm(H_final)

logits = lm_head(x)
logits = softcap(logits, cap=15)

if targets:
    task_loss = cross_entropy(logits, targets)
    tau = get_tau(progress)  # warm-up schedule
    total_loss = task_loss + tau * ponder_cost
    return total_loss
return logits
```

**τ warm-up schedule:**
- progress 0.0→0.1: τ = 0.0
- progress 0.1→0.5: τ = tau_max * (progress - 0.1) / 0.4
- progress 0.5→1.0: τ = tau_max

## Config Changes

```python
@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12       # unused for ACT model, kept for compat
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"  # unused for ACT (single window)
    max_steps: int = 8      # K — ACT unrolled steps
    tau_max: float = 0.01   # ponder penalty target coefficient
```

`build_model_config` updated signature:

```python
def build_model_config(depth, vocab_size, max_steps=8, tau_max=0.01,
                       aspect_ratio=ASPECT_RATIO, head_dim=HEAD_DIM):
    """Compute model dimensions from depth and aspect ratio.

    Args:
        depth: Controls n_embd via aspect_ratio (wider model = more params).
               NOT the number of layers — the shared block is always 1 layer.
        max_steps: K — ACT unrolled steps (controls compute depth).
        tau_max: Target ponder penalty coefficient.
    """
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=1,           # single shared block
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        max_steps=max_steps,
        tau_max=tau_max,
    )
```

`depth` retains its existing meaning (controls model width via `depth * aspect_ratio`). `n_layer` is hardcoded to 1. `max_steps` and `tau_max` are new parameters passed through to GPTConfig.

## Weight Initialization

| Parameter | Init | Rationale |
|-----------|------|-----------|
| `wte.weight` | normal(0, 1) | Unchanged |
| `lm_head.weight` | normal(0, 0.001) | Unchanged |
| `block.attn.c_q/c_k/c_v` | uniform(-s, s) where s = √3 * n_embd^(-0.5) | Unchanged |
| `block.attn.c_proj` | zeros | Output zero at init → block is pass-through |
| `block.mlp.c_fc` | uniform(-s, s) | Unchanged |
| `block.mlp.c_proj` | zeros | Output zero at init → MLP is pass-through |
| `attn_res.W_q` | zeros | Kimi approach: uniform depth-attention at start |
| `W_halt.weight` | zeros | Neutral start |
| `W_halt.bias` | -3.0 | sigmoid(-3)≈0.05 → use all steps initially |

At init: c_proj=0 means block output is zero, so h_k = x_k. W_q=0 means uniform AttnRes. Combined: early training is a weighted-average pass-through. Gradients flow cleanly.

## Optimizer Integration

Parameter groups for `setup_optimizer`:

| Group | Optimizer | Parameters |
|-------|-----------|------------|
| Muon (matrix) | MuonAdamW | `act_loop.block.attn.c_q/c_k/c_v/c_proj`, `act_loop.block.mlp.c_fc/c_proj`, `act_loop.attn_res.W_q` |
| AdamW (embedding) | AdamW | `transformer.wte` |
| AdamW (unembedding) | AdamW | `lm_head` |
| AdamW (scalar) | AdamW | `act_loop.W_halt.weight`, `act_loop.W_halt.bias` |

## FLOPs Estimation

```
per_step = 6 * (block_params + attn_res_params) + 12 * n_head * head_dim * seq_len
total = per_step * max_steps  # training always runs all K
```

Inference FLOPs are lower by a factor of `avg_steps_used / max_steps`.

## Training Loop Changes

1. Pass `progress` to `model.forward()` for τ scheduling (already computed for LR)
2. Log `avg_steps_used` alongside loss and MFU for ACT observability
3. No other changes needed — gradient accumulation, LR scheduling, etc. all work as-is

## Observability

`ACTLoop.forward` returns three values:
- `H_final` — aggregated output tensor
- `ponder_cost` — scalar for loss (mean of Σ p_k * k)
- `expected_steps` — mean expected steps per token (same value as ponder_cost, but semantically distinct for logging)

The training loop logs `expected_steps` per iteration (e.g., "avg_steps: 3.2/8"), giving direct visibility into whether ACT is learning to halt early. Note: `cumulative_halt` is always 1.0 after the loop (final step forces remainder), so it cannot be used for observability.

## Future Extensions

- **Scale K to 16/32+** once baseline validated — parameter count stays constant
- **Option C (single mega-block):** The architecture already supports this; just set K high enough
- **MLX port:** After CUDA validation, port AttnRes + ACTLoop to MLX backend
- **Value embeddings:** Could reintroduce as a per-step or shared mechanism if beneficial
- **Block AttnRes:** If K grows very large, partition steps into blocks and attend over block representatives (Kimi Step 5) to reduce O(K²d) to O(N) where N ≪ K
