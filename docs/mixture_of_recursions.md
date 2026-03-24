# Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation

**Authors:** Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron Courville, Se-Young Yun

arXiv: 2507.10524v3

## Abstract

Scaling language models unlocks impressive capabilities, but the accompanying computational and memory demands make both training and deployment expensive. Existing efficiency efforts typically target either parameter sharing or adaptive computation, leaving open the question of how to attain both simultaneously. We introduce **Mixture-of-Recursions (MoR)**, a unified framework that combines the two axes of efficiency inside a single Recursive Transformer. MoR reuses a shared stack of layers across recursion steps to achieve parameter efficiency, while lightweight routers enable adaptive token-level thinking by dynamically assigning different recursion depths to individual tokens. This allows MoR to focus quadratic attention computation only among tokens still active at a given recursion depth, further improving memory access efficiency by selectively caching only their key-value pairs. Beyond these core mechanisms, we also propose a KV sharing variant that reuses KV pairs from the first recursion, specifically designed to further decrease memory footprint. Across model scales ranging from 135M to 1.7B parameters, MoR forms a new Pareto frontier: at equal training FLOPs and smaller model sizes, it significantly lowers validation perplexity and improves few-shot accuracy, while delivering higher throughput compared with vanilla and existing recursive baselines.

---

## 1. Introduction

Scaling Transformer networks to hundreds of billions of parameters has unlocked impressive few-shot generalization and reasoning abilities. However, the accompanying memory footprint and computational requirements make both training and deployment outside hyperscale data centers challenging. This has motivated researchers to seek alternative "efficient" designs along two main axes:

1. **Parameter efficiency** -- reducing or sharing model weights (layer tying, MoE)
2. **Adaptive computation** -- spending more compute only when it is needed (early exit)

Recursive Transformers -- models that repeatedly apply the same shared layers multiple times -- offer a strong foundation due to their built-in weight sharing. However, prior attempts at dynamic recursion have been constrained by requiring additional specialized training procedures or facing challenges in efficient deployment. Most approaches default to fixed-depth recursion, applying the same computation to every token.

### MoR Unifies Three Efficiency Paradigms

MoR trains lightweight routers end-to-end to assign token-specific recursion depths. It simultaneously:

1. **Ties weights** to cut parameters
2. **Routes tokens** to cut redundant FLOPs
3. **Caches key-values recursion-wise** to cut memory traffic

All inside a single architecture.

Conceptually, MoR provides a pre-training framework for **latent space reasoning** -- performing non-verbal thinking by iteratively applying a single parameter block. Unlike approaches that deliberate on augmented continuous prompts before generation, MoR enables this latent thinking directly during the decoding of each token. The routing mechanism facilitates adaptive reasoning along the model's vertical axis, moving beyond the uniform, fixed thinking depth common in prior work.

### Contributions

- **Unified framework:** First architecture to unify parameter sharing, token-level adaptive thinking depth, and memory-efficient KV caching within a single framework
- **Dynamic recursion routing:** Router trained from scratch to assign dynamic per-token recursion depths, eliminating costly post-hoc routing stages used in conventional early-exit methods
- **Extensive empirical validation:** Across 135M to 1.7B parameters under equal compute budgets, MoR establishes a new Pareto frontier
- **Efficient architecture:** Dramatically reduces training FLOPs by selectively engaging only essential sequences in attention. Reduction in KV cache sizes leads to enhanced inference throughput, further boosted by continuous depth-wise batching

---

## 2. Method

### 2.1 Preliminaries

#### Recursive Transformers

The standard Transformer constructs token representations through L unique layers. At time step t, the hidden state evolves as:

```
h_t^{l+1} = f(h_t^l; Phi_l)
```

where l = 0, ..., L-1 and Phi_l represents the parameters of the l-th layer.

Recursive Transformers reduce parameter count by reusing layers across depth. Instead of L distinct sets of weights, they partition the model into N_r recursion blocks, where each block uses a shared pool of parameters Phi'. This allows more computation (increased effective depth) without increasing parameter size.

#### Parameter-Sharing Strategies

Four strategies for reusing layers across recursion steps (example: L=9 layers, N_r=3 recursions):

| Strategy | Unrolled Layer Order | Description |
|----------|---------------------|-------------|
| **Cycle** | [(0,1,2),(0,1,2),(0,1,2)] | Layers repeat cyclically across recursion blocks |
| **Sequence** | [(0,0,0),(1,1,1),(2,2,2)] | Each layer repeats consecutively before moving to next |
| **Middle-Cycle** | Unique first/last layers, cycle intermediates | Preserves full-capacity Phi_0 and Phi_{L-1} |
| **Middle-Sequence** | Unique first/last layers, sequence intermediates | Preserves endpoints, sequences middle layers |

All have the same effective number of layers when unrolled (L=9), but differ in ordering. **Middle variants** retain full capacity at boundary layers while sharing intermediate weights.

#### Training and Inference Efficiency in Recursive Models

- **Parameter efficiency:** Reduces unique trainable parameters by factor N_r
- **Distributed training (FSDP):** A single all-gather operation supports N_r iterations vs. 1 previously (N_r iter/gather vs. 1 iter/gather)
- **Continuous depth-wise batching:** Tokens at different recursion stages can be grouped into a single batch since they all use the same parameter block, eliminating idle GPU periods (bubbles)

#### Limitations of Prior Work

- Distinct KV caches still used for each depth -- fails to reduce cache sizes, high retrieval latency remains a bottleneck
- Fixed recursion depth ignores varying token complexity
- Post-hoc early-exit methods require separate training phases that degrade performance
- Dynamic paths create missing KV pairs at subsequent recursion depths for exited tokens

### 2.2 Mixture-of-Recursions

MoR dynamically adjusts recursion step for each token during pretraining and inference via two core components: (1) a routing mechanism assigning token-specific recursion steps, and (2) a KV caching strategy defining how KV pairs are stored and utilized at each recursive step.

#### 2.2.1 Routing Strategies

##### Expert-Choice Routing

Each recursion depth acts as an "expert" and selects its preferred top-k tokens. At recursion step r, the router computes a scalar score:

```
g_t^r = G(theta_r^T * H_t^r)
```

where H_t^r is the hidden state input to recursion block r, theta_r are routing parameters, and G is an activation function (sigmoid or tanh). The top-k tokens are selected:

```
H_t^{r+1} = g_t^r * f(H_t^r, Phi') + H_t^r    if g_t^r > P_beta(G^r)
H_t^{r+1} = H_t^r                                otherwise
```

where P_beta(G^r) is the beta-percentile threshold over all scores at recursion step r.

**Hierarchical filtering:** Only tokens selected at step r can be re-evaluated at r+1, simulating early-exit behavior while learning from scratch. Deeper layers encode increasingly abstract/sparse information, so this prioritizes computation for the most demanding tokens.

**Capacity alignment:** To compare with token-choice under equal compute, expert-choice top-k budgets match token-choice's expected distribution. Under perfect balance with N_r recursions, step j processes fraction (N_r - j + 1) / N_r of tokens. E.g., for N_r=3: steps 1,2,3 handle {3/3, 2/3, 1/3} of tokens.

##### Token-Choice Routing

Each token commits to a complete recursion path from the start via a single routing decision. Given hidden state H_t^1, the router computes:

```
g_t = G(theta_r^T * H_t^1)
```

The token is assigned to expert i = argmax_j g_t^j, corresponding to sequentially applying recursion i times:

```
H_t^{r+1} = g_t^r * f(H_t^r, Phi') + H_t^1    if r = i (final recursion)
H_t^{r+1} = g_t^r * f(H_t^r, Phi')             otherwise
```

##### Strengths and Limitations

| Property | Expert-Choice | Token-Choice |
|----------|--------------|--------------|
| Load balancing | Perfect (static top-k) | Requires balancing loss |
| Information leakage | Yes (causality violation) | No |
| Mitigation needed | Auxiliary router/loss | Balancing loss or loss-free algorithms |
| Decision point | Per recursion step | Single upfront decision |

#### 2.2.2 KV Caching Strategies

##### Recursion-wise KV Caching

Only tokens routed to a given recursion step store their KV entries at that level. Attention is restricted to locally cached tokens. This promotes block-local computation and improves memory efficiency.

- **KV memory reduction:** (N_r + 1) / 2N_r times vanilla (assuming capacity factors follow N_r/N_r, ..., 1/N_r)
- **Attention FLOPs reduction:** (k / N_ctx)^2 per layer vs. vanilla

##### Recursive KV Sharing

All tokens traverse at least the first recursion block. KV pairs are cached exclusively at this initial step and reused across all subsequent recursions:
- Query length shortens at each depth based on selection capacity
- Key/value lengths consistently maintain full sequence length
- All tokens access past context without recomputation

**Trade-off:**
- **Memory:** Maximal savings (1/N_r of vanilla)
- **Attention FLOPs:** Only decrease by k/N_ctx (not squared)
- **Bottleneck:** High volume of KV IO still leads to decoding bottleneck

| Strategy | KV Memory | KV Cache IO | Attention FLOPs | Prefill Skip |
|----------|-----------|-------------|-----------------|--------------|
| Recursion-wise Caching | (N_r+1)/2N_r | (N_r+1)/2N_r | (k/N_ctx)^2 | No |
| Recursive Sharing | 1/N_r | 1 (full) | k/N_ctx | Yes (Cycle only) |

---

## 3. Experiments

### Setup

- **Architecture:** Llama-based Transformer
- **Dataset:** FineWeb-Edu deduplicated subset (from SmolLM-Corpus)
- **Evaluation:** FineWeb-edu validation set + six few-shot benchmarks (LambadaOpenAI, HellaSwag, PIQA, WinoGrande, ARC-Easy, MMLU)

### 3.1 Main Results (360M Scale)

All models trained under equal 16.5e18 FLOPs budget:

| Model | Params | Tokens | NLL | Few-shot Avg | LD | HS | PQ | WG | ARC | MMLU |
|-------|--------|--------|-----|-------------|-----|-----|-----|-----|-----|------|
| Vanilla | 315M | 20B | 2.7824 | 42.3 | 32.0 | 37.8 | 65.6 | 50.5 | 39.6 | 28.0 |
| Recursive M-Cyc Nr=2 | 167M | 20B | 2.8079 | 42.6 | 34.2 | 36.3 | 65.3 | 52.7 | 36.4 | 30.9 |
| Recursive M-Cyc Nr=3 | 118M | 20B | 2.8466 | 41.5 | 32.1 | 34.9 | 64.2 | 51.8 | 36.3 | 29.5 |
| Recursive M-Cyc Nr=4 | 98M | 20B | 2.8781 | 41.0 | 31.4 | 33.8 | 63.9 | 51.1 | 36.1 | 29.5 |
| **MoR Expert/Cache Nr=2** | **167M** | **27B** | **2.7511** | **43.1** | 33.2 | 37.2 | 66.1 | 52.3 | 39.5 | 30.4 |
| MoR Expert/Cache Nr=3 | 118M | 30B | 2.7925 | 42.6 | 32.6 | 35.8 | 64.4 | 53.2 | 39.2 | 30.4 |
| MoR Expert/Cache Nr=4 | 98M | 30B | 2.8204 | 41.6 | 30.7 | 34.3 | 65.0 | 50.3 | 37.3 | 32.1 |

**Key result:** MoR with expert-choice routing and N_r=2 achieves **43.1% few-shot accuracy vs. 42.3% baseline**, using **50% fewer parameters** under equal FLOPs.

#### Fixed Token Budget (20B tokens)

| Model | FLOPs (e18) | NLL | Few-shot |
|-------|------------|-----|----------|
| MoR Expert/Cache Nr=2 | 12.3 | 2.7749 | 42.9 |
| MoR Expert/Cache Nr=3 | 11.0 | 2.8246 | 41.8 |
| MoR Expert/Cache Nr=4 | 11.0 | 2.8519 | 41.5 |

At a fixed 20B token budget, MoR **reduces training FLOPs by ~25%** while maintaining accuracy.

### 3.2 IsoFLOP Scaling Analysis

Four model scales (135M, 360M, 730M, 1.7B) evaluated across three FLOPs budgets (2e18, 5e18, 16.5e18).

- MoR consistently outperforms recursive baselines across all model sizes and compute budgets
- At the smallest scale (135M), vanilla slightly outperforms MoR -- likely due to a recursive capacity bottleneck -- but this gap closes rapidly at scale
- MoR's compute-optimal scaling favors **increasing model capacity over training length** -- the quality of the shared parameter block itself becomes critical

### 3.3 Inference Throughput

360M scale, sequence length sampled from normal distribution (mean 256):

| Model | Fixed Batch (32) | Max Batch | Speedup (Max) |
|-------|-----------------|-----------|---------------|
| Vanilla | 1.0x | 1.0x | -- |
| MoR-2 | ~1.4x | -- | -- |
| MoR-3 | ~1.6x | -- | -- |
| MoR-4 | ~1.8x | **2.06x** | **2.06x** |

Increasing recursion depth leads to more tokens exiting early and further reduction in KV cache usage, boosting throughput significantly. **Continuous depth-wise batching** maintains high GPU utilization by immediately replacing completed sequences with incoming tokens during decoding.

---

## 4. Ablation Studies

### 4.1 Parameter Sharing Strategies

Comparison at 360M scale, 10B tokens, N_r=3:

| Strategy | Validation NLL |
|----------|---------------|
| **Middle-Cycle** | **~2.83 (lowest)** |
| Cycle | ~2.87 |
| Sequence | ~2.88 |
| Middle-Sequence | ~2.91 |

**Middle-Cycle consistently achieves the lowest validation loss.**

### 4.2 Routing Strategy Ablations

#### Expert-Choice Router

| Configuration | Sampling | Function | Architecture | z-loss | Dead Tokens % | NLL | Few-shot |
|--------------|----------|----------|--------------|--------|---------------|-----|----------|
| Aux Router | sigmoid | MLP | -- | -- | 0.0 | 2.8893 | 39.4 |
| Aux Router | tanh | MLP | -- | -- | 66.7 | 2.8720 | 36.2 |
| Aux Loss | sigmoid | MLP | -- | -- | 0.0 | 2.8816 | 40.0 |
| Aux Loss | tanh | MLP | -- | -- | 0.0 | 2.9933 | 38.8 |
| **Aux Loss** | **sigmoid** | **Linear** | **--** | **--** | **0.1** | **2.8667** | **40.1** |
| Aux Loss | sigmoid | W-MLP | -- | -- | 0.4 | 2.8716 | 39.4 |
| Aux Loss | sigmoid | Linear | z-loss | -- | 0.0 | 2.8824 | 40.0 |

**Best expert-choice config:** Auxiliary loss + sigmoid + linear router.

#### Token-Choice Router

| Balancing | Function | Architecture | z-loss | MaxVio | NLL | Few-shot |
|-----------|----------|--------------|--------|--------|-----|----------|
| Loss (0.1) | softmax | MLP | yes | 0.200 | 3.0239 | 38.5 |
| Loss (0.01) | softmax | MLP | yes | 0.682 | 2.9118 | 39.4 |
| Loss-free | softmax | MLP | yes | 0.852 | 2.9081 | 39.4 |
| Loss-free | sigmoid | MLP | yes | 1.281 | 3.0188 | 37.6 |
| Loss (0.1) | softmax | Linear | yes | 0.492 | 2.9974 | 38.4 |
| Loss (0.1) | softmax | W-MLP | yes | 0.384 | 3.0293 | 38.8 |
| **Loss (0.1)** | **softmax** | **MLP** | **no** | **0.266** | **2.9358** | **39.1** |

**Best token-choice config:** Balancing loss (alpha=0.1) + softmax + MLP + no z-loss.

### 4.3 KV Caching Strategy Ablations

360M scale, 10B tokens:

| Architecture | KV Strategy | NLL | Few-shot |
|-------------|-------------|-----|----------|
| Vanilla | Standard | 2.8437 | 40.2 |
| Vanilla | Shared | 2.8456 | 40.3 |
| Recursive | Standard | 2.8412 | 39.8 |
| Recursive | Shared | 2.8431 | 39.9 |
| MoR-Expert | Recursion-wise | 2.8651 | 40.1 |
| MoR-Expert | Recursive Share | 2.9124 | 38.7 |
| MoR-Token | Recursion-wise | 2.9052 | 39.6 |
| MoR-Token | Recursive Share | 2.8963 | 39.8 |

**Findings:**
- KV sharing works robustly even in parameter-shared architectures
- KV sharing **degrades** expert-choice routing but **benefits** token-choice routing
- Recursion-wise caching is the better default for expert-choice

---

## 5. Analysis

### 5.1 Compute-Optimal Scaling

Under isoFLOP constraints, MoR exhibits a distinct compute-optimal scaling behavior. The flatter slope of MoR's optimal path indicates that it **benefits more significantly from increases in parameter count** (model size) than from training on more tokens. This suggests the quality of the shared parameter block itself becomes the critical factor.

### 5.2 Router Score Analysis

Expert-choice router with auxiliary loss achieves **perfect separation** in router outputs:
- Selected tokens: concentrated near routing score 1.0
- Unselected tokens: clustered near 0.0

This clean separation validates that the auxiliary loss effectively trains the router to make crisp binary decisions.

### 5.3 Routing Behavior Patterns

Router decisions correlate with contextual predictability:
- **Fewer recursions needed:** Subword continuations, closing punctuation, predictable tokens
- **More recursions needed:** Content words, unpredictable tokens, tokens requiring deeper reasoning

### 5.4 Test-Time Scaling

Increasing recursion depth at inference improves generation quality:

| Base Model | +1 Recursion | Cumulative Log-likelihood Improvement |
|------------|-------------|--------------------------------------|
| N_r=2 | +1 depth | ~0.08--0.10 |
| N_r=3 | +1 depth | ~0.06--0.08 |
| N_r=4 | +1 depth | ~0.04--0.06 |

Deeper recursion enables each subsequent step to specialize further in refining the token representation, leading to better performance. This enables **dynamic computation allocation beyond the training configuration**.

---

## 6. Related Work

### Recursive Transformers

Development from Universal Transformers through Relaxed Recursive Transformers with LoRA adapters. Recent work on latent reasoning via recurrent depth.

### Adaptive Computation

Early-exit methods, speculative decoding techniques, and Mixture-of-Depths (MoD) which reframed adaptive depth as a routing problem enabling finer-grained conditional compute.

### Routing Mechanisms

Traditional token-choice routing in sparse MoE frameworks and expert-choice routing variants that enforce a static compute budget by capping the number of tokens processed per layer.

### Key-Value Caching

KV quantization, selective entry retention, and head-sharing mechanisms. KV caches generated in early recursions can be reused in later ones, complementing existing optimization strategies.

### Latent Reasoning

Fixed-depth reasoning approaches vs. emerging work on adaptive latent reasoning, where looping mechanisms offer flexibility to allocate computation where it is most needed.

---

## 7. Conclusion

MoR presents a unified Transformer architecture that simultaneously leverages parameter sharing, adaptive recursion depth, and efficient KV caching without compromising model quality. The framework dynamically assigns recursion depths to tokens via lightweight routers and selectively caches key-value states, reducing both quadratic attention computation and memory access costs.

---

## 8. Limitations and Future Work

1. **Reasoning MoR models:** Exploring how the router can dynamically learn to adjust to the necessity of chain-of-thought (CoT) chains when post-trained on actual reasoning datasets. Advanced routing strategies could align recursion depth with reasoning complexity.

2. **Further scaling:** Experiments limited to 1.7B parameters. Directions include increasing non-shared block size, exploring depth-specific LoRA or expert parallelism, and continued pre-training from existing vanilla LLM checkpoints.

3. **Adaptive capacity control:** Perfect router separation under auxiliary loss complicates post-training capacity adjustment. A more adaptive design supporting different capacities during both training and inference is needed.

4. **Sparse algorithms compatibility:** Structured sparsity for selective subnetwork activation. Pruning or quantization are highly complementary to MoR.

5. **Multimodal expansion:** MoR's recursion block is inherently modality-agnostic, allowing adaptive depth to extend beyond text to vision, speech, and unified architectures.

---

## Key Takeaways for Implementation

1. **Middle-Cycle is the best parameter sharing strategy** -- preserves unique first/last layers while cycling intermediates
2. **Expert-choice routing is superior to token-choice** for language modeling quality (43.1% vs 40.0% few-shot at N_r=3)
3. **Best expert-choice config:** Auxiliary loss + sigmoid activation + linear router architecture
4. **Best token-choice config:** Balancing loss (alpha=0.1) + softmax + MLP router + no z-loss
5. **N_r=2 is the sweet spot** -- best quality/efficiency trade-off (43.1% few-shot, 50% fewer params)
6. **Recursion-wise KV caching preferred for expert-choice;** KV sharing can benefit token-choice
7. **Continuous depth-wise batching** is key for inference throughput -- eliminates GPU idle periods
8. **Test-time scaling works** -- adding recursion depth at inference improves generation quality
9. **Scaling favors model size over training length** under fixed FLOPs
10. **Efficiency gains:** 46-67% parameter reduction, ~25% training FLOPs reduction, up to 2.06x inference throughput
