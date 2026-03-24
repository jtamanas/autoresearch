# Attention Residuals

**Kimi Team (Moonshot AI)**
arXiv: 2603.15031
GitHub: https://github.com/MoonshotAI/Attention-Residuals

## Abstract

Residual connections with PreNorm are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer's contribution.

**Attention Residuals (AttnRes)** replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, input-dependent weights.

**Block AttnRes** partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes is a practical drop-in replacement for standard residual connections with minimal overhead.

Integrated into **Kimi Linear** (48B total / 3B activated parameters) and pre-trained on 1.4T tokens, AttnRes mitigates PreNorm dilution, yields more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

---

## 1. Introduction

Standard residual connections (`h_l = h_{l-1} + f_{l-1}(h_{l-1})`) are the de facto building block of modern LLMs. The update is widely understood as a *gradient highway* that enables stable training at depth. But residuals also define how information aggregates across depth: unrolling the recurrence shows that every layer receives the same uniformly-weighted sum of all prior layer outputs -- with no mechanism to selectively emphasize or suppress individual layer contributions.

### The Problem

With PreNorm, hidden-state magnitudes grow as O(L) with depth, progressively diluting each layer's relative contribution. Early-layer information is buried and cannot be selectively retrieved; empirically, a significant fraction of layers can be pruned with minimal loss.

### The Insight

There is a formal duality between depth-wise accumulation and the sequential recurrence in RNNs. Just as Transformers replaced temporal recurrence with attention for sequences, AttnRes replaces fixed depth-wise accumulation with softmax attention over depth.

### Contributions

1. **Attention Residuals.** Replaces fixed residual accumulation with learned softmax attention over depth. Block AttnRes reduces memory/communication from O(Ld) to O(Nd). Through a unified structured-matrix analysis, standard residuals and prior recurrence-based variants correspond to depth-wise *linear* attention, while AttnRes performs depth-wise *softmax* attention.

2. **Infrastructure for scale.** Cross-stage caching eliminates redundant transfers under pipeline parallelism; a two-phase inference strategy amortizes cross-block attention via online softmax. Training overhead is marginal; inference latency overhead is < 2%.

3. **Comprehensive evaluation.** Scaling law experiments, component ablations, and downstream benchmarks on a 48B-parameter model pre-trained on 1.4T tokens demonstrate consistent improvements. AttnRes mitigates PreNorm dilution with bounded hidden-state magnitudes and more uniform gradient distribution.

---

## 2. Motivation

### Notation

- `B x T x d`: batch of input sequences (batch size, sequence length, hidden dimension)
- `h_l in R^d`: hidden state entering layer l, where l in {1, ..., L}
- `h_1`: token embedding
- `f_l`: transformation applied by layer l (each self-attention or MLP is an individual layer)

### Residual Learning

Each layer updates the hidden state as:

```
h_l = h_{l-1} + f_{l-1}(h_{l-1})
```

Expanding: `h_l = h_1 + sum_{i=1}^{l-1} f_i(h_i)`.

The identity mapping ensures a direct gradient path from the loss to any layer regardless of depth:

```
dL/dh_l = dL/dh_L * prod_{j=l}^{L-1} (I + df_j/dh_j)
```

### Generalizing Residuals

Highway networks introduce learned element-wise gates:

```
h_l = (1 - g_l) * h_{l-1} + g_l * f_{l-1}(h_{l-1})
```

Both standard residual and Highway are instances of a weighted recurrence `h_l = alpha_l * h_{l-1} + beta_l * f_{l-1}(h_{l-1})`.

### Limitations

Whether fixed or gated, each layer can only access its immediate input `h_{l-1}` -- a single compressed state conflating all earlier outputs:

1. **No selective access:** Different layer types (attention vs. MLP) receive the same aggregated state
2. **Irreversible loss:** Information lost through aggregation cannot be selectively recovered
3. **Output growth:** Later layers learn increasingly larger outputs to gain influence, destabilizing training

---

## 3. Attention Residuals: A Unified View of Time and Depth

### The Duality of Time and Depth

Like RNNs over time, residual connections compress all prior information into a single state over depth. The proposed methodology for depth:

```
h_l = alpha_{0->l} * h_1 + sum_{i=1}^{l-1} alpha_{i->l} * f_i(h_i)
```

where `alpha_{i->l}` are layer-specific attention weights satisfying `sum_{i=0}^{l-1} alpha_{i->l} = 1`.

Network depth is typically modest (L < 1000), making O(L^2) attention over depth computationally feasible.

### 3.1 Full Attention Residuals

Attention weights use a kernel function `phi(q, k) = exp(q^T RMSNorm(k))` with normalization:

```
alpha_{i->l} = phi(q_l, k_i) / sum_{j=0}^{l-1} phi(q_l, k_j)
```

For each layer l:
- **Query:** `q_l = w_l` (a layer-specific learnable vector in R^d)
- **Key = Value:** `k_i = v_i = h_1` if i=0, else `f_i(h_i)`

The input to layer l:
```
h_l = sum_{i=0}^{l-1} alpha_{i->l} * v_i
```

**Cost:** O(L^2 d) arithmetic and O(Ld) memory per token.

**Key design choice:** The pseudo-query `w_l` is a learned parameter *decoupled* from the layer's forward computation. This allows attention weights for any group of layers to be computed in parallel.

**Overhead:** In vanilla training, the O(Ld) memory overlaps with activations already retained for backprop (no additional overhead). At scale with activation recomputation and pipeline parallelism, these activations must be explicitly preserved and communicated -- motivating Block AttnRes.

### 3.2 Block Attention Residuals

Partitions L layers into N blocks. Within each block, layer outputs are reduced to a single representation via summation. Across blocks, full attention is applied over only N block-level representations plus the token embedding.

**Intra-Block Accumulation:**
```
b_n = sum_{j in B_n} f_j(h_j)
```

where `b_n^i` is the partial sum over the first i layers in block n.

**Inter-Block Attention:**

For the i-th layer in block n, the value matrix is:
- If i = 1 (first layer of block n): `V = [b_0, b_1, ..., b_{n-1}]`
- If i >= 2 (subsequent layers): `V = [b_0, b_1, ..., b_{n-1}, b_n^{i-1}]`

where `b_0 = h_1` (the token embedding is always included).

**Efficiency:**
- Memory: O(L) -> O(N)
- Computation: O(L^2) -> O(N^2)
- N = L recovers Full AttnRes; N = 1 reduces to standard residual connections
- Empirically, **N ~ 8 recovers most of the benefit** across model scales

---

## 4. Infrastructure Design

### 4.1 Training

#### Pipeline Communication

With standard residuals, pipeline parallelism transfers a fixed-size hidden state between stages. Block AttnRes requires all accumulated block representations at each stage.

**Naive cost** (interleaved pipeline, P physical stages, V virtual stages, C = PV total chunks):
```
Comm_naive = C(C-1)/2 * N_p * d
```

**Cross-stage caching:** Blocks received during earlier virtual stages remain in local memory and need not be re-transmitted. First virtual stage (v=1) has no cache; for v >= 2, each transition conveys only the ~P*N_p incremental blocks.

```
Comm_cached = P(P-1)/2 * N_p * d  +  (V-1) * P^2 * N_p * d
```

This reduces peak per-transition cost from O(C) to O(P) -- a V-fold improvement enabling full overlap with computation during steady-state 1F1B.

**Memory overhead:** Each block stored exactly once across all V virtual stages. Per-layer activation footprint is identical to standard architectures. End-to-end training overhead under pipeline parallelism: **< 4%**.

### 4.2 Inference

#### Two-Phase Computation Strategy

The layer-wise attention computation resembles autoregressive decoding, where block representations serve as a shared KV cache reused across layers.

**Phase 1 (Parallel inter-block attention):** All S = L/N queries within a block are batched into a single matrix multiplication against cached block representations. Returns outputs and softmax statistics (max and log-sum-exp). Amortizes memory access from S reads to 1.

**Phase 2 (Sequential intra-block attention):** Computes intra-block attention sequentially using the evolving partial sum, then merges with Phase 1 via online softmax. Naturally admits kernel fusion with surrounding operations.

**Per-layer memory access cost:** `(N/S + 5)d` for Block AttnRes -- substantially lower than prior methods like mHC (34d with m=4 streams).

| Method | Total I/O (symbolic) | Total I/O (typical, L=128, N=8) |
|--------|---------------------|--------------------------------|
| Standard Residuals | 3d | 3d |
| mHC (m=4 streams) | (8m+2)d + 2m^2 + 4m | 34d |
| Full AttnRes | (S+N)d | 24d |
| **Block AttnRes** | **(N/S + 5)d** | **5.5d** |

End-to-end inference latency overhead: **< 2%** on typical workloads.

#### Memory-Efficient Prefilling

Block representations during prefilling require N * T * d elements (15 GB for 128K-token, 8 blocks). Mitigated by sharding along the sequence dimension across P tensor-parallel devices. Combined with chunked prefill (16K chunks), overhead reduces to **< 0.3 GB per device**.

---

## 5. Experiments

### Architecture Details

Based on **Kimi Linear** (Moonlight / DeepSeek-V3 design): MoE Transformer interleaving Kimi Delta Attention (KDA) and Multi-Head Latent Attention (MLA) layers in 3:1 ratio, each followed by MoE feed-forward.

AttnRes introduces only one RMSNorm and one pseudo-query vector `w_l in R^d` per layer -- negligible parameter count. **All pseudo-query vectors must be initialized to zero** (ensures uniform initial attention weights, preventing training volatility).

### 5.1 Scaling Laws

Five model sizes (194M -- 528M activated params), three variants per size (Baseline, Full AttnRes, Block AttnRes N~8), trained with 8192-token context and cosine LR schedule. Hyperparameters selected under the baseline (conservative comparison).

| Act. Params | Tokens | Baseline | Block AttnRes | Full AttnRes | mHC(-lite) |
|------------|--------|----------|---------------|--------------|------------|
| 194M | 38.7B | 1.931 | 1.909 | **1.899** | 1.906 |
| 241M | 45.4B | 1.895 | 1.875 | 1.874 | **1.869** |
| 296M | 62.1B | 1.829 | 1.809 | **1.804** | 1.807 |
| 436M | 87.9B | 1.766 | 1.746 | **1.737** | 1.747 |
| 528M | 119.0B | 1.719 | 1.693 | **1.692** | 1.694 |

**Fitted scaling curves:**
- Baseline: L = 1.891 * C^{-0.057}
- Block AttnRes: L = 1.870 * C^{-0.058}
- Full AttnRes: L = 1.865 * C^{-0.057}

At 5.6 PFLOP/s-days, Block AttnRes reaches 1.692 vs Baseline's 1.714, equivalent to a **1.25x compute advantage**. The gap between Full and Block AttnRes narrows with scale (0.001 at the largest size).

### 5.2 Main Results (48B Model)

**Configuration:** 27 Transformer blocks (54 layers), 8/256 routed experts + 1 shared expert, 48B total / 3B activated params. Block AttnRes with 6 layers/block -> 9 blocks + token embedding = 10 depth-wise sources.

**Training:** 4096-token context, Muon optimizer, WSD LR schedule, 8M token batch size. Two stages: (i) WSD pre-training on 1T tokens, (ii) mid-training on ~400B high-quality tokens. Then context extension to 32K tokens.

#### Training Dynamics

- **Validation loss:** AttnRes consistently lower, gap widens during decay phase
- **Output magnitude:** Baseline shows monotonic growth (PreNorm dilution); Block AttnRes confines growth within each block via selective aggregation at block boundaries (bounded periodic pattern)
- **Gradient magnitude:** Baseline has disproportionately large gradients in earliest layers; Block AttnRes produces substantially more uniform gradient distribution via softmax competition

#### Downstream Performance

| Category | Benchmark | Baseline | AttnRes |
|----------|-----------|----------|---------|
| *General* | MMLU | 73.5 | **74.6** |
| | MMLU-Pro | **52.2** | **52.2** |
| | GPQA-Diamond | 36.9 | **44.4** |
| | BBH | 76.3 | **78.0** |
| | ARC-Challenge | 64.6 | **65.7** |
| | HellaSwag | 83.2 | **83.4** |
| | TriviaQA | 69.9 | **71.8** |
| *Math & Code* | GSM8K | 81.7 | **82.4** |
| | MGSM | 64.9 | **66.1** |
| | Math | 53.5 | **57.1** |
| | CMath | 84.7 | **85.1** |
| | HumanEval | 59.1 | **62.2** |
| | MBPP | 72.0 | **73.9** |
| *Chinese* | CMMLU | 82.0 | **82.9** |
| | C-Eval | 79.6 | **82.5** |

Largest improvements on multi-step reasoning (GPQA-Diamond +7.5, Math +3.6) and code generation (HumanEval +3.1), consistent with the hypothesis that improved depth-wise information flow benefits compositional tasks.

### 5.3 Ablation Study

Based on the 436M (16-head) model. All models share identical hyperparameters and compute budget.

**Comparison with prior methods:**
| Method | Val. Loss |
|--------|-----------|
| PreNorm Baseline | 1.766 |
| DenseFormer (fixed, input-independent scalars) | 1.767 |
| mHC (m parallel streams, learned mixing matrices) | 1.747 |
| Block AttnRes (N=8) | 1.746 |
| Full AttnRes | **1.737** |

**Cross-layer access granularity:**
| Method | Val. Loss |
|--------|-----------|
| Baseline | 1.766 |
| Sliding Window (W=8 + embedding) | 1.764 |
| Block AttnRes (S=4) | 1.746 |
| Full AttnRes | **1.737** |

Sliding window improves over baseline but falls well short of Block/Full AttnRes -- selectively accessing *distant* layers matters more than attending to many nearby ones.

Block size sweep: loss degrades gracefully as S grows. S=2,4,8 all near 1.746; S=16,32 move toward baseline. In practice, **~8 blocks** is fixed for infrastructure efficiency.

**Component ablations:**

| Ablation | Val. Loss | Notes |
|----------|-----------|-------|
| Full AttnRes (default) | **1.737** | |
| + Input-dependent query (h_l projection) | **1.731** | Lower loss but adds d*d projection + sequential decoding |
| - Query/key (input-independent scalars) | 1.749 | Content-dependent weighting matters |
| sigmoid instead of softmax | 1.741 | softmax's competitive normalization forces sharper selection |
| Multihead depth attention (H=16) | 1.752 | Optimal depth mixture is largely uniform across channels |
| Remove RMSNorm on keys | 1.743 (Full) / 1.750 (Block) | Prevents large-magnitude outputs from dominating |

### 5.4 Optimal Architecture Analysis

Controlled capacity reallocation study: fixed compute (6.5e19 FLOPs) and active parameters (~2.3e8), 25 configurations on a 5x5 grid over `d_model/L_b` and `H/L_b`.

- Both baseline and AttnRes share a pattern: loss decreases with growing d_model/L_b and shrinking H/L_b, with optima at H/L_b ~ 0.3
- AttnRes achieves lower loss in **all 25 configurations** (by 0.019--0.063)
- **Key difference in optimum location:** Baseline optimal at d_model/L_b ~ 60 (loss 1.847); AttnRes shifts to d_model/L_b ~ 45 (loss 1.802) -- a deeper, narrower network
- AttnRes can exploit additional depth more effectively

### 5.5 Learned AttnRes Patterns

Three key observations from visualized attention weights:

1. **Preserved locality:** Each layer attends most strongly to its immediate predecessor, but selective off-diagonal concentrations emerge (learned skip connections beyond standard residual)
2. **Layer specialization:** The embedding retains non-trivial weight throughout (especially in pre-attention layers). Pre-MLP inputs show sharper diagonal reliance; pre-attention inputs maintain broader receptive fields
3. **Block AttnRes preserves structure:** Diagonal dominance, embedding persistence, and layer specialization all transfer from full to block variant

---

## 6. Discussions

### 6.1 Sequence-Depth Duality

The duality extends across multiple variants:

| Sequence Side | Depth Side | Mechanism |
|--------------|------------|-----------|
| Linear Attention / RNN | Standard Residual | Fixed additive recurrence |
| Gated Linear (RetNet, GLA) | Highway Networks | Data-dependent gates |
| Delta Rule (DeltaNet) | DDL | Erase-and-write update |
| GLA (gated linear attention) | MRLA | Gated cross-element attention |
| **Softmax Attention (Transformer)** | **AttnRes** | **Full cross-element softmax attention** |

AttnRes goes beyond refining the recurrent update -- it replaces depth-wise recurrence with direct cross-layer attention, just as Transformers replaced temporal recurrence with self-attention.

### 6.2 Residual Connections as Structured Matrices

A **depth mixing matrix** `M in R^{L x L}` formalizes all variants, where `M_{i->l}` is the weight layer l assigns to the output of layer i. The semiseparable rank of M provides a unified lens:

| Method | M Structure | Semiseparable Rank |
|--------|------------|-------------------|
| Standard Residual | All-ones lower triangular | 1 |
| Highway | Input-dependent, cumulative products | 1 (input-dependent) |
| (m)HC | Learned transition matrices | m |
| Full AttnRes | Dense, input-dependent | L (full rank) |
| Block AttnRes | Between N and N+S | Interpolates |

**Key insight:** Standard residuals and prior recurrence-based variants are depth-wise *linear* attention. AttnRes generalizes them to depth-wise *softmax* attention -- completing for depth the same linear-to-softmax transition that proved transformative over sequences.

### Residual Method Taxonomy

| Method | Update Rule | Weight Type | Source |
|--------|------------|------------|--------|
| **Single-state recurrence** | | | |
| Residual | h_l = h_{l-1} + f_{l-1}(h_{l-1}) | Fixed | h_{l-1} |
| ReZero | h_l = h_{l-1} + alpha_l * f_{l-1}(h_{l-1}) | Static | h_{l-1} |
| LayerScale | h_l = h_{l-1} + diag(lambda_l) * f_{l-1}(h_{l-1}) | Static | h_{l-1} |
| Highway | h_l = (1-g_l)*h_{l-1} + g_l*f_{l-1}(h_{l-1}) | Dynamic | h_{l-1} |
| DeepNorm | h_l = Norm(alpha*h_{l-1} + f_{l-1}(h_{l-1})) | Fixed | h_{l-1} |
| **Multi-state recurrence** | | | |
| SiameseNorm | 2 parallel streams (PreNorm + PostNorm) | Fixed | 2 streams |
| HC/mHC | H_l = H_{l-1}*A_l + f(H_{l-1}*alpha)*beta^T | Dynamic | m streams |
| DDL | Delta-rule erase-and-write | Dynamic | d_v streams |
| **Cross-layer access** | | | |
| DenseFormer | Learned per-layer scalar coefficients | Static | All prior |
| MRLA | Sigmoid-gated, separable q-k product | Dynamic | All prior |
| **AttnRes (Full)** | **softmax attention with pseudo-query** | **Dynamic** | **All prior** |
| **AttnRes (Block)** | **softmax attention over N block reps** | **Dynamic** | **Block reps** |

---

## 7. Conclusion

AttnRes replaces fixed, uniform residual accumulation with learned, input-dependent depth-wise attention. Block AttnRes with ~8 blocks recovers most of the gains of Full AttnRes while keeping memory/communication practical. Together with cross-stage caching and two-phase computation, it is a drop-in replacement incurring only marginal training overhead and < 2% inference latency overhead. Finer-grained blocking remains a promising direction as hardware constraints relax.

---

## Key Takeaways for Implementation

1. **Pseudo-queries must be initialized to zero** -- ensures uniform initial weights, critical for training stability
2. **~8 blocks is the sweet spot** for block count across model scales
3. **RMSNorm on keys is essential** -- prevents magnitude differences from biasing attention
4. **softmax > sigmoid** for depth attention -- competitive normalization forces sharper selection
5. **Single-head depth attention > multi-head** -- optimal depth mixture is uniform across channels
6. **Input-dependent queries improve loss further** (1.731 vs 1.737) but add d*d params + sequential decoding cost
7. **Block boundaries define dispatch granularity** for the two-phase inference optimization
