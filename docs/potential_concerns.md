# ACT + AttnRes: Potential Concerns

Cross-reference of the implementation plan against Mixture-of-Recursions (MoR) [Bae et al., arXiv:2507.10524v3] and Attention Residuals (AttnRes) [Kimi/Moonshot AI, arXiv:2603.15031], in the context of this repo's existing LLM architecture.

---

## 1. No Training FLOPs Savings

MoR's headline result is **25% training FLOPs reduction** by selectively engaging only routed tokens in attention at each recursion depth [MoR, Sec 3.1: "At a fixed 20B token budget, MoR reduces training FLOPs by ~25%"]. Expert-choice routing skips non-selected tokens entirely, and attention FLOPs scale as `(k/N_ctx)^2` per layer [MoR, Sec 2.2.2].

Our ACT approach runs **all K steps during training** -- post-halt steps get `p_k=0` via remainder clamping, so they contribute zero to `H_final` and gradients, but the forward/backward computation still executes. FLOPs savings come only at inference via early exit.

**Mitigation:** This is a deliberate simplicity trade-off. ACT gives a fully differentiable, static computation graph suitable for `torch.compile`. If training efficiency becomes critical, MoR-style discrete routing could be layered on later.

---

## 2. Optimal Recursion Depth May Be Low

MoR found **N_r=2 is the sweet spot** -- best quality/efficiency trade-off at 43.1% few-shot accuracy with 50% fewer parameters [MoR, Sec 3.1, Table]. Higher recursion depths (N_r=3,4) showed diminishing returns. At the smallest scale (135M), vanilla slightly outperformed MoR, suggesting a "recursive capacity bottleneck" [MoR, Sec 3.2].

Our spec defaults to `max_steps=8`. If the model converges to `expected_steps ~ 2-3` (which the halting mechanism may naturally discover), the extra steps are wasted compute during training.

**Mitigation:** The tau warm-up schedule (off for first 10% of training, ramp to 50%) gives representations time to form before pressuring early exit. Monitor `expected_steps` -- if it consistently stays low, reduce `max_steps` to save training time. The spec's "Scale K to 16/32+" future extension should be approached cautiously given MoR's finding that N_r=2 dominates.

---

## 3. AttnRes Favors Deeper-Narrower Architectures

The AttnRes paper's optimal architecture analysis found that AttnRes shifts the optimum from `d_model/L_b ~ 60` (baseline) to `d_model/L_b ~ 45` -- a **deeper, narrower network** [AttnRes, Sec 5.4: "AttnRes shifts to d_model/L_b ~ 45 (loss 1.802) -- a deeper, narrower network"]. AttnRes can exploit additional depth more effectively than baseline architectures.

Our config's `depth` parameter controls width only (`n_embd = depth * aspect_ratio`), while compute depth is `max_steps`. The current default (`depth=8` -> `n_embd=512`, `max_steps=8`) was inherited from the baseline and may not be optimal for the ACT+AttnRes architecture.

**Mitigation:** After baseline validation, sweep `depth` vs `max_steps` under fixed parameter budget. The AttnRes finding suggests we may benefit from lower `depth` (narrower) with higher `max_steps` (deeper).

---

## 4. Shared KV Cache vs Recursion-Wise Caching

The spec uses shared KV cache across all steps (MoR's "Recursive KV Sharing" strategy). MoR found this **degrades expert-choice routing** but **benefits token-choice routing** [MoR, Sec 4.3: "KV sharing degrades expert-choice routing but benefits token-choice routing"]. Recursion-wise caching (separate KV per depth) was the better default for expert-choice.

ACT with continuous halting is neither expert-choice nor token-choice, so the impact is unclear. Shared KV means all steps attend to the same key-value pairs -- deeper steps cannot specialize their attention context.

**Mitigation:** At K=8 and small model scale, shared KV is acceptable and simpler. If depth-specialized attention patterns emerge as important, recursion-wise caching is a straightforward extension.

---

## 5. Input-Dependent Queries Diverge from AttnRes Default

The AttnRes paper's default uses **input-independent** learned query vectors `w_l` (one per layer). Our spec uses **input-dependent** queries via `q = W_q(h_prev)`. The paper ablated this variant and found it improves loss (1.731 vs 1.737) but adds a `d x d` projection and forces sequential decoding [AttnRes, Sec 5.3].

With weight sharing, input-dependent queries are arguably necessary -- a single `W_q` must serve all K steps, so it needs the input to differentiate between them. Per-step learned vectors would require K separate parameters, breaking weight sharing.

**Mitigation:** This is a well-motivated adaptation. The `d x d` cost is amortized across K steps and negligible at K=8. Sequential decoding cost is irrelevant during training (all steps run anyway). At inference, the sequential nature is inherent to the ACT loop regardless.

---

## 6. Removing Value Embeddings and Sliding Windows

The existing model uses ResFormer-style value embeddings with input-dependent gating and SSSL sliding window attention patterns. Both are removed in the ACT architecture.

- **Value embeddings** provide a direct token-identity signal to the attention mechanism, bypassing the learned key-value pathway. Removing them forces the model to learn this mapping entirely through the shared block's attention weights.
- **Sliding window patterns** (short/long alternation) reduce attention FLOPs for some layers. With a single shared block using full-window attention at every step, attention cost per step is higher.

**Mitigation:** The spec notes value embeddings as a future extension ("Could reintroduce as a per-step or shared mechanism if beneficial"). For sliding windows, the single-block architecture makes per-step window variation awkward (all steps share the same block configuration). If attention cost becomes a bottleneck, a fixed short window for the shared block could be revisited.

---

## 7. Block-Internal Residuals Interact with AttnRes

The existing `Block` class uses standard pre-LN residual connections internally: `x = x + self.attn(norm(x), ...)` followed by `x = x + self.mlp(norm(x))`. AttnRes operates *between* steps (selecting which prior `h_k` to attend to), while these internal residuals operate *within* each step.

The AttnRes paper studied this at the per-layer level where each "layer" is a single sub-layer (attn or MLP) [AttnRes, Sec 5.5: "Pre-MLP inputs show sharper diagonal reliance; pre-attention inputs maintain broader receptive fields"]. Our architecture applies AttnRes at the full-block level (attn + MLP together), meaning the depth attention has coarser granularity.

**Mitigation:** This matches the Block AttnRes variant from the paper, where groups of layers are treated as blocks. The paper found ~8 blocks recovers most of the benefit [AttnRes, Sec 3.2: "N ~ 8 recovers most of the benefit"]. With K=8 steps, we have 8 block-level representations plus h_0, which falls in the paper's recommended range.
