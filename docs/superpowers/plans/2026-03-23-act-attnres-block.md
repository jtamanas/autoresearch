# ACT + AttnRes Block Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fixed-depth multi-block Transformer with a single weight-shared block governed by Adaptive Computation Time (ACT) and Attention Residuals (AttnRes).

**Architecture:** A single shared Block is unrolled K (max_steps) times inside an ACTLoop. AttnRes replaces fixed skip connections with depth-wise softmax attention over prior step outputs. A learned halting probability per token enables early exit at inference. Parameter count is constant regardless of compute depth.

**Tech Stack:** PyTorch, CUDA backend, MuonAdamW optimizer

**Spec:** `docs/superpowers/specs/2026-03-23-act-attnres-block-design.md`

---

## File Structure

| Action | File | Responsibility |
|--------|------|---------------|
| Modify | `experiment/config.py` | Add `max_steps`, `tau_max` to GPTConfig; update `build_model_config`; add `get_tau` |
| Modify | `experiment/cuda/model.py` | Add `AttnRes`, `ACTLoop` modules; rewrite `GPT` class |
| Modify | `experiment/cuda/training_loop.py` | Pass `progress` to model; log `expected_steps` |
| Create | `experiment/cuda/tests/test_act.py` | Tests for AttnRes, ACTLoop, and rewritten GPT |
| Modify | `experiment/cuda/tests/conftest.py` | Add ACT exports to `_make_train_mod`; update fixtures |
| Modify | `experiment/cuda/tests/test_model.py` | Remove tests for removed features; update remaining |
| Modify | `experiment/cuda/tests/test_config.py` | Update field count, build_model_config signature tests |
| Modify | `experiment/cuda/tests/test_integration.py` | Update mini training loops, build_model_config tests |
| Modify | `experiment/cuda/tests/test_regression.py` | New golden values for ACT architecture |

---

### Task 1: Config Changes

**Files:**
- Modify: `experiment/config.py:17-54`
- Modify: `experiment/cuda/tests/test_config.py`

- [ ] **Step 1: Write failing tests for new config fields**

Add to `experiment/cuda/tests/test_config.py`:

```python
# In TestGPTConfigDefaults class:
def test_default_max_steps(self):
    from experiment.config import GPTConfig
    cfg = GPTConfig()
    assert cfg.max_steps == 8

def test_default_tau_max(self):
    from experiment.config import GPTConfig
    cfg = GPTConfig()
    assert cfg.tau_max == 0.01

# In TestBuildModelConfig class:
def test_build_model_config_max_steps_passthrough(self):
    from experiment.config import build_model_config
    cfg = build_model_config(depth=8, vocab_size=32768, max_steps=12)
    assert cfg.max_steps == 12

def test_build_model_config_tau_max_passthrough(self):
    from experiment.config import build_model_config
    cfg = build_model_config(depth=8, vocab_size=32768, tau_max=0.05)
    assert cfg.tau_max == 0.05

def test_build_model_config_n_layer_always_one(self):
    from experiment.config import build_model_config
    cfg = build_model_config(depth=8, vocab_size=32768)
    assert cfg.n_layer == 1

# New test class:
class TestGetTau:
    """Tau warm-up schedule for ponder cost."""

    def test_zero_during_warmup(self):
        from experiment.config import get_tau
        assert get_tau(0.0) == 0.0
        assert get_tau(0.05) == 0.0
        assert get_tau(0.09) == 0.0

    def test_ramps_during_middle(self):
        from experiment.config import get_tau
        val = get_tau(0.3, tau_max=0.01)
        expected = 0.01 * (0.3 - 0.1) / 0.4
        assert val == pytest.approx(expected, abs=1e-10)

    def test_full_after_half(self):
        from experiment.config import get_tau
        assert get_tau(0.5, tau_max=0.01) == pytest.approx(0.01)
        assert get_tau(0.75, tau_max=0.01) == pytest.approx(0.01)
        assert get_tau(1.0, tau_max=0.01) == pytest.approx(0.01)

    def test_boundary_at_0_1(self):
        from experiment.config import get_tau
        assert get_tau(0.1, tau_max=0.01) == pytest.approx(0.0)

    def test_custom_tau_max(self):
        from experiment.config import get_tau
        assert get_tau(0.5, tau_max=0.1) == pytest.approx(0.1)
        assert get_tau(0.5, tau_max=0.0) == pytest.approx(0.0)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_config.py::TestGPTConfigDefaults::test_default_max_steps experiment/cuda/tests/test_config.py::TestGetTau -v 2>&1 | head -30`

Expected: FAIL — `max_steps` and `get_tau` don't exist yet.

- [ ] **Step 3: Implement config changes**

Update `experiment/config.py`:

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

Update `build_model_config`:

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

Add `get_tau`:

```python
def get_tau(progress, tau_max=0.01):
    """Tau warm-up schedule for ponder cost penalty.

    0.0-0.1: off (let representations form)
    0.1-0.5: linear ramp to tau_max
    0.5-1.0: hold at tau_max
    """
    if progress < 0.1:
        return 0.0
    elif progress < 0.5:
        return tau_max * (progress - 0.1) / 0.4
    else:
        return tau_max
```

Also update `test_field_count_exactly_seven` → `test_field_count_exactly_nine` in test_config.py:

```python
def test_field_count_exactly_nine(self):
    """GPTConfig should have exactly 9 fields."""
    from dataclasses import fields
    from experiment.config import GPTConfig
    f = fields(GPTConfig)
    assert len(f) == 9, f"Expected 9 fields, got {len(f)}: {[fi.name for fi in f]}"
```

Update `test_signature_accepts_explicit_params` in TestBuildModelConfig:

```python
def test_signature_accepts_explicit_params(self):
    from experiment.config import build_model_config
    import inspect
    sig = inspect.signature(build_model_config)
    params = list(sig.parameters.keys())
    assert "depth" in params
    assert "vocab_size" in params
    assert "max_steps" in params
    assert "tau_max" in params
    assert "aspect_ratio" in params
    assert "head_dim" in params
```

Update `test_depth_8_n_layer` in TestBuildModelConfig:

```python
def test_depth_8_n_layer(self):
    """n_layer should always be 1 (single shared block)."""
    from experiment.config import build_model_config
    cfg = build_model_config(depth=8, vocab_size=32768)
    assert cfg.n_layer == 1
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_config.py -v 2>&1 | tail -30`

Expected: All config tests PASS. Some tests that checked for exactly 7 fields or `window_pattern` in build_model_config signature will fail unless updated in Step 3.

- [ ] **Step 5: Commit**

```bash
git add experiment/config.py experiment/cuda/tests/test_config.py
git commit -m "feat(config): add max_steps, tau_max, get_tau for ACT architecture"
```

---

### Task 2: AttnRes Module

**Files:**
- Modify: `experiment/cuda/model.py` (add AttnRes class after `Block`)
- Create: `experiment/cuda/tests/test_act.py`

- [ ] **Step 1: Write failing tests for AttnRes**

Create `experiment/cuda/tests/test_act.py`:

```python
"""Tests for ACT + AttnRes architecture modules."""

import math

import pytest
import torch
import torch.nn.functional as F

from experiment.config import GPTConfig
from experiment.cuda.model import AttnRes


class TestAttnRes:
    @pytest.fixture
    def config(self):
        return GPTConfig(
            sequence_len=64, vocab_size=256,
            n_layer=1, n_head=2, n_kv_head=2, n_embd=64,
            max_steps=4, tau_max=0.01,
        )

    def test_output_shape(self, config):
        """AttnRes output should match input shape [B, T, D]."""
        attn_res = AttnRes(config)
        h_0 = torch.randn(2, 8, config.n_embd)
        x_k = attn_res(h_0, [h_0])
        assert x_k.shape == (2, 8, config.n_embd)

    def test_single_history_passthrough(self, config):
        """With W_q=0 and single history entry, output equals input."""
        attn_res = AttnRes(config)
        torch.nn.init.zeros_(attn_res.W_q.weight)
        h_0 = torch.randn(1, 4, config.n_embd)
        x_k = attn_res(h_0, [h_0])
        assert torch.allclose(x_k, h_0, atol=1e-5)

    def test_uniform_attention_with_zero_wq(self, config):
        """With W_q=0 and two history entries, output is uniform average."""
        attn_res = AttnRes(config)
        torch.nn.init.zeros_(attn_res.W_q.weight)
        h_0 = torch.randn(1, 4, config.n_embd)
        h_1 = torch.randn(1, 4, config.n_embd)
        x_k = attn_res(h_1, [h_0, h_1])
        expected = 0.5 * h_0 + 0.5 * h_1
        assert torch.allclose(x_k, expected, atol=1e-5)

    def test_no_bias(self, config):
        """W_q should have no bias."""
        attn_res = AttnRes(config)
        assert attn_res.W_q.bias is None

    def test_wq_dimensions(self, config):
        """W_q should be Linear(n_embd, n_embd)."""
        attn_res = AttnRes(config)
        assert attn_res.W_q.in_features == config.n_embd
        assert attn_res.W_q.out_features == config.n_embd

    def test_gradient_flows(self, config):
        """Gradients should flow through AttnRes to W_q."""
        attn_res = AttnRes(config)
        h_0 = torch.randn(1, 4, config.n_embd)
        h_1 = torch.randn(1, 4, config.n_embd, requires_grad=True)
        x_k = attn_res(h_1, [h_0, h_1])
        x_k.sum().backward()
        assert attn_res.W_q.weight.grad is not None
        assert h_1.grad is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py::TestAttnRes -v 2>&1 | head -20`

Expected: FAIL — `AttnRes` not importable.

- [ ] **Step 3: Implement AttnRes**

Add to `experiment/cuda/model.py` after the `Block` class (after line 113):

```python
class AttnRes(nn.Module):
    """Selective depth-wise attention over computational history."""

    def __init__(self, config):
        super().__init__()
        self.W_q = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, h_prev, state_history):
        """
        Args:
            h_prev: [B, T, D] — previous step output (used for query)
            state_history: list of [B, T, D] — all states so far including h_0
        Returns:
            x_k: [B, T, D] — weighted combination of history states
        """
        q = self.W_q(h_prev)                           # [B, T, D]
        keys = torch.stack(state_history)               # [K, B, T, D]
        normed_keys = F.rms_norm(keys, (keys.size(-1),))
        scores = (q * normed_keys).sum(dim=-1)          # [K, B, T]
        alpha = F.softmax(scores, dim=0)                # [K, B, T]
        x_k = (alpha.unsqueeze(-1) * keys).sum(dim=0)   # [B, T, D]
        return x_k
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py::TestAttnRes -v`

Expected: All 7 AttnRes tests PASS.

- [ ] **Step 5: Commit**

```bash
git add experiment/cuda/model.py experiment/cuda/tests/test_act.py
git commit -m "feat(model): add AttnRes module for depth-wise attention"
```

---

### Task 3: ACTLoop Module

**Files:**
- Modify: `experiment/cuda/model.py` (add ACTLoop class after AttnRes)
- Modify: `experiment/cuda/tests/test_act.py` (add ACTLoop tests)

- [ ] **Step 1: Write failing tests for ACTLoop**

Add to `experiment/cuda/tests/test_act.py`:

```python
from experiment.cuda.model import AttnRes, ACTLoop, Block


class TestACTLoop:
    @pytest.fixture
    def config(self):
        return GPTConfig(
            sequence_len=64, vocab_size=256,
            n_layer=1, n_head=2, n_kv_head=2, n_embd=64,
            max_steps=4, tau_max=0.01,
        )

    @pytest.fixture
    def cos_sin(self, config):
        head_dim = config.n_embd // config.n_head
        T = 8
        cos = torch.randn(1, T, 1, head_dim // 2)
        sin = torch.randn(1, T, 1, head_dim // 2)
        return cos, sin

    def test_returns_three_values(self, config, cos_sin):
        """ACTLoop.forward should return (H_final, ponder_cost, expected_steps)."""
        loop = ACTLoop(config)
        h_0 = torch.randn(1, 8, config.n_embd)
        result = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert len(result) == 3

    def test_h_final_shape(self, config, cos_sin):
        """H_final should have shape [B, T, D]."""
        loop = ACTLoop(config)
        h_0 = torch.randn(2, 8, config.n_embd)
        H_final, _, _ = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert H_final.shape == (2, 8, config.n_embd)

    def test_ponder_cost_is_scalar(self, config, cos_sin):
        """ponder_cost should be a scalar."""
        loop = ACTLoop(config)
        h_0 = torch.randn(1, 8, config.n_embd)
        _, ponder_cost, _ = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert ponder_cost.shape == ()

    def test_expected_steps_in_range(self, config, cos_sin):
        """expected_steps should be between 1.0 and max_steps."""
        loop = ACTLoop(config)
        h_0 = torch.randn(1, 8, config.n_embd)
        _, _, expected_steps = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert expected_steps.item() >= 1.0
        assert expected_steps.item() <= config.max_steps

    def test_expected_steps_equals_ponder_cost(self, config, cos_sin):
        """expected_steps and ponder_cost should be the same value."""
        loop = ACTLoop(config)
        h_0 = torch.randn(1, 8, config.n_embd)
        _, ponder_cost, expected_steps = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert torch.allclose(ponder_cost, expected_steps)

    def test_gradient_flows(self, config, cos_sin):
        """Gradients should flow through ACTLoop."""
        loop = ACTLoop(config)
        h_0 = torch.randn(1, 8, config.n_embd, requires_grad=True)
        H_final, ponder_cost, _ = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        loss = H_final.sum() + ponder_cost
        loss.backward()
        assert h_0.grad is not None
        assert loop.W_halt.weight.grad is not None

    def test_w_halt_dimensions(self, config):
        """W_halt should be Linear(n_embd, 1, bias=True)."""
        loop = ACTLoop(config)
        assert loop.W_halt.in_features == config.n_embd
        assert loop.W_halt.out_features == 1
        assert loop.W_halt.bias is not None

    def test_has_block_and_attn_res(self, config):
        """ACTLoop should contain a Block and AttnRes."""
        loop = ACTLoop(config)
        assert isinstance(loop.block, Block)
        assert isinstance(loop.attn_res, AttnRes)

    def test_inference_early_exit(self, config, cos_sin):
        """In eval mode, loop should still produce valid output."""
        loop = ACTLoop(config)
        loop.eval()
        h_0 = torch.randn(1, 8, config.n_embd)
        with torch.no_grad():
            H_final, ponder_cost, expected_steps = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        assert H_final.shape == (1, 8, config.n_embd)
        assert expected_steps.item() >= 1.0

    def test_high_halt_bias_uses_fewer_steps(self, config, cos_sin):
        """With high halt bias (sigmoid >> 0.5), expected_steps should be low."""
        loop = ACTLoop(config)
        # Set halt bias very high so sigmoid ≈ 1.0, halting at step 1
        torch.nn.init.constant_(loop.W_halt.bias, 10.0)
        torch.nn.init.zeros_(loop.W_halt.weight)
        h_0 = torch.randn(1, 8, config.n_embd)
        _, _, expected_steps = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        # With sigmoid(10) ≈ 1.0, nearly all probability on step 1
        assert expected_steps.item() < 1.5
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py::TestACTLoop -v 2>&1 | head -20`

Expected: FAIL — `ACTLoop` not importable.

- [ ] **Step 3: Implement ACTLoop**

Add to `experiment/cuda/model.py` after the `AttnRes` class:

```python
class ACTLoop(nn.Module):
    """Adaptive Computation Time loop with AttnRes and shared Block."""

    def __init__(self, config, attn_fn=None):
        super().__init__()
        self.max_steps = config.max_steps
        self.attn_res = AttnRes(config)
        self.block = Block(config, layer_idx=0, attn_fn=attn_fn)
        self.W_halt = nn.Linear(config.n_embd, 1, bias=True)

    def forward(self, h_0, idx, cos_sin, window_size):
        """
        Args:
            h_0: [B, T, D] — initial hidden state (normed embeddings)
            idx: token ids (unused, reserved for future value embeddings)
            cos_sin: tuple of (cos, sin) rotary embedding tensors
            window_size: tuple for attention window
        Returns:
            H_final: [B, T, D] — halting-weighted output
            ponder_cost: scalar — mean of sum(p_k * k), used for loss
            expected_steps: scalar — same as ponder_cost, for logging
        """
        cumulative_halt = 0.0
        ponder_cost = 0.0
        H_final = 0.0
        state_history = [h_0]

        for k in range(1, self.max_steps + 1):
            # 1. AttnRes: selective read from depth history
            x_k = self.attn_res(state_history[-1], state_history)

            # 2. Shared Block: CausalSelfAttention + MLP
            h_k = self.block(x_k, ve=None, cos_sin=cos_sin, window_size=window_size)
            state_history.append(h_k)

            # 3. Halting probability
            raw_p_k = torch.sigmoid(self.W_halt(h_k))  # [B, T, 1]

            # 4. Remainder-safe clamping
            if k == self.max_steps:
                p_k = 1.0 - cumulative_halt  # force remainder
            else:
                p_k = torch.minimum(raw_p_k, 1.0 - cumulative_halt)

            cumulative_halt = cumulative_halt + p_k
            ponder_cost = ponder_cost + p_k * k
            H_final = H_final + p_k * h_k

            # Inference early exit
            if not self.training and (cumulative_halt >= 1.0).all():
                break

        expected_steps = ponder_cost.mean()
        ponder_cost_scalar = ponder_cost.mean()
        return H_final, ponder_cost_scalar, expected_steps
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py::TestACTLoop -v`

Expected: All 11 ACTLoop tests PASS.

- [ ] **Step 5: Commit**

```bash
git add experiment/cuda/model.py experiment/cuda/tests/test_act.py
git commit -m "feat(model): add ACTLoop module with halting and AttnRes"
```

---

### Task 4: GPT Model Rewrite

**Files:**
- Modify: `experiment/cuda/model.py:116-317` (rewrite GPT class)
- Modify: `experiment/cuda/tests/test_act.py` (add GPT tests)

- [ ] **Step 1: Write failing tests for rewritten GPT**

Add to `experiment/cuda/tests/test_act.py`:

```python
from experiment.cuda.model import AttnRes, ACTLoop, Block, GPT


class TestACTGPT:
    @pytest.fixture
    def config(self):
        return GPTConfig(
            sequence_len=64, vocab_size=256,
            n_layer=1, n_head=2, n_kv_head=2, n_embd=64,
            max_steps=4, tau_max=0.01,
        )

    @pytest.fixture
    def model(self, config):
        m = GPT(config)
        m.init_weights()
        m.float()
        return m

    def test_has_act_loop(self, config):
        """GPT should have an act_loop attribute."""
        model = GPT(config)
        assert hasattr(model, 'act_loop')
        assert isinstance(model.act_loop, ACTLoop)

    def test_no_old_attributes(self, config):
        """GPT should not have resid_lambdas, x0_lambdas, value_embeds."""
        model = GPT(config)
        assert not hasattr(model, 'resid_lambdas')
        assert not hasattr(model, 'x0_lambdas')
        assert not hasattr(model, 'value_embeds')
        assert not hasattr(model, 'window_sizes')

    def test_forward_logits_shape(self, model, config):
        """Forward without targets returns logits [B, T, vocab_size]."""
        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits = model(idx)
        assert logits.shape == (2, 16, config.vocab_size)

    def test_forward_loss_scalar(self, model, config):
        """Forward with targets returns scalar loss."""
        idx = torch.randint(0, config.vocab_size, (2, 16))
        targets = torch.randint(0, config.vocab_size, (2, 16))
        loss = model(idx, targets, progress=0.5)
        assert loss.shape == ()
        assert loss.dtype == torch.float32

    def test_forward_backward(self, model, config):
        """Forward + backward should complete and produce gradients."""
        idx = torch.randint(0, config.vocab_size, (2, 16))
        targets = torch.randint(0, config.vocab_size, (2, 16))
        loss = model(idx, targets, progress=0.5)
        loss.backward()
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad

    def test_logits_softcapped(self, model, config):
        """Logits should be softcapped to [-15, 15]."""
        idx = torch.randint(0, config.vocab_size, (2, 16))
        logits = model(idx)
        assert logits.max().item() <= 15.0 + 1e-5
        assert logits.min().item() >= -15.0 - 1e-5

    def test_logits_are_float32(self, model, config):
        """Logits should be float32."""
        idx = torch.randint(0, config.vocab_size, (1, 8))
        logits = model(idx)
        assert logits.dtype == torch.float32

    def test_ponder_cost_increases_loss(self, model, config):
        """With tau > 0, loss should be higher than with tau = 0."""
        torch.manual_seed(42)
        idx = torch.randint(0, config.vocab_size, (2, 16))
        targets = torch.randint(0, config.vocab_size, (2, 16))
        loss_no_ponder = model(idx, targets, progress=0.0)
        loss_with_ponder = model(idx, targets, progress=0.5)
        assert loss_with_ponder.item() > loss_no_ponder.item()

    def test_expected_steps_stored(self, model, config):
        """After forward, ACTLoop should have _expected_steps."""
        idx = torch.randint(0, config.vocab_size, (2, 16))
        targets = torch.randint(0, config.vocab_size, (2, 16))
        model(idx, targets, progress=0.5)
        assert hasattr(model.act_loop, '_expected_steps')
        es = model.act_loop._expected_steps
        assert es.shape == ()
        assert es.item() >= 1.0
        assert es.item() <= config.max_steps

    def test_init_weights_halt_bias(self, config):
        """W_halt bias should be initialized to -3.0."""
        model = GPT(config)
        model.init_weights()
        model.float()
        assert model.act_loop.W_halt.bias.data[0].item() == pytest.approx(-3.0)

    def test_init_weights_halt_weight_zeros(self, config):
        """W_halt weight should be initialized to zeros."""
        model = GPT(config)
        model.init_weights()
        model.float()
        assert torch.allclose(
            model.act_loop.W_halt.weight,
            torch.zeros_like(model.act_loop.W_halt.weight)
        )

    def test_init_weights_attn_res_zeros(self, config):
        """AttnRes W_q should be initialized to zeros."""
        model = GPT(config)
        model.init_weights()
        model.float()
        assert torch.allclose(
            model.act_loop.attn_res.W_q.weight,
            torch.zeros_like(model.act_loop.attn_res.W_q.weight)
        )

    def test_init_weights_c_proj_zeros(self, config):
        """Block c_proj and mlp.c_proj should be zero-initialized."""
        model = GPT(config)
        model.init_weights()
        model.float()
        block = model.act_loop.block
        assert torch.allclose(block.attn.c_proj.weight, torch.zeros_like(block.attn.c_proj.weight))
        assert torch.allclose(block.mlp.c_proj.weight, torch.zeros_like(block.mlp.c_proj.weight))

    def test_estimate_flops_positive(self, model):
        """estimate_flops() should return a positive number."""
        assert model.estimate_flops() > 0

    def test_estimate_flops_scales_with_max_steps(self):
        """FLOPs should scale linearly with max_steps."""
        cfg4 = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256, max_steps=4)
        cfg8 = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256, max_steps=8)
        m4 = GPT(cfg4); m4.init_weights(); m4.float()
        m8 = GPT(cfg8); m8.init_weights(); m8.float()
        assert m8.estimate_flops() == pytest.approx(m4.estimate_flops() * 2, rel=0.01)

    def test_num_scaling_params(self, model):
        """num_scaling_params should return dict with expected keys."""
        counts = model.num_scaling_params()
        assert "wte" in counts
        assert "lm_head" in counts
        assert "act_loop" in counts
        assert "total" in counts
        assert counts["total"] == sum(p.numel() for p in model.parameters())

    def test_setup_optimizer_returns_muon_adamw(self, model):
        """setup_optimizer should return a MuonAdamW."""
        from experiment.cuda.optimizer import MuonAdamW
        opt = model.setup_optimizer()
        assert isinstance(opt, MuonAdamW)

    def test_setup_optimizer_all_params_covered(self, model):
        """All parameters should be in some optimizer group."""
        opt = model.setup_optimizer()
        opt_params = set()
        for g in opt.param_groups:
            for p in g["params"]:
                opt_params.add(id(p))
        model_params = set(id(p) for p in model.parameters())
        assert opt_params == model_params

    def test_sequence_length_boundary(self, model, config):
        """Model should handle max sequence length."""
        idx = torch.randint(0, config.vocab_size, (1, config.sequence_len))
        logits = model(idx)
        assert logits.shape == (1, config.sequence_len, config.vocab_size)

    def test_batch_independence(self, model, config):
        """Different batch elements should produce different outputs."""
        idx = torch.randint(0, config.vocab_size, (2, 8))
        idx[1] = (idx[0] + 1) % config.vocab_size
        logits = model(idx)
        assert not torch.allclose(logits[0], logits[1])


class TestACTMiniTraining:
    def test_training_3_steps(self):
        """Training for 3 steps should not crash and loss should not explode."""
        config = GPTConfig(
            sequence_len=32, vocab_size=64,
            n_layer=1, n_head=2, n_kv_head=2, n_embd=32,
            max_steps=4, tau_max=0.01,
        )
        model = GPT(config)
        model.init_weights()
        model.float()
        optimizer = model.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        B, T = 4, 16
        torch.manual_seed(42)
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = torch.randint(0, config.vocab_size, (B, T))
        losses = []
        for step in range(3):
            model.zero_grad(set_to_none=True)
            loss = model(idx, targets, progress=step / 10)
            assert torch.isfinite(loss).item(), f"Loss not finite at step {step}"
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        assert all(l > 0 for l in losses)
        assert losses[-1] < losses[0] * 10, f"Loss exploded: {losses}"

    def test_training_10_steps_loss_decreases(self):
        """Training for 10 steps should show loss decrease."""
        config = GPTConfig(
            sequence_len=32, vocab_size=64,
            n_layer=1, n_head=2, n_kv_head=2, n_embd=32,
            max_steps=4, tau_max=0.01,
        )
        model = GPT(config)
        model.init_weights()
        model.float()
        optimizer = model.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        B, T = 8, 16
        torch.manual_seed(123)
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = idx.clone()
        losses = []
        for step in range(10):
            model.zero_grad(set_to_none=True)
            loss = model(idx, targets, progress=0.0)  # tau=0 for clean signal
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"
        )

    def test_deterministic_with_seed(self):
        """Two runs with same seed should produce identical results."""
        def run_once(seed):
            config = GPTConfig(
                sequence_len=64, vocab_size=256,
                n_layer=1, n_head=2, n_kv_head=2, n_embd=64,
                max_steps=4, tau_max=0.01,
            )
            torch.manual_seed(seed)
            model = GPT(config)
            model.init_weights()
            model.float()
            optimizer = model.setup_optimizer(
                embedding_lr=0.01, unembedding_lr=0.001,
                matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
            )
            torch.manual_seed(seed + 1000)
            idx = torch.randint(0, config.vocab_size, (2, 8))
            targets = torch.randint(0, config.vocab_size, (2, 8))
            model.zero_grad(set_to_none=True)
            loss = model(idx, targets, progress=0.0)
            loss.backward()
            optimizer.step()
            return loss.item()

        loss1 = run_once(42)
        loss2 = run_once(42)
        assert loss1 == loss2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py::TestACTGPT::test_has_act_loop experiment/cuda/tests/test_act.py::TestACTGPT::test_no_old_attributes -v 2>&1 | head -20`

Expected: FAIL — GPT still has the old architecture.

- [ ] **Step 3: Rewrite GPT class**

Replace the entire `GPT` class in `experiment/cuda/model.py` (lines 116-317) with:

```python
class GPT(nn.Module):
    def __init__(self, config: GPTConfig, attn_fn: Optional[Callable] = None):
        super().__init__()
        self.config = config
        self.attn_fn = attn_fn
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.act_loop = ACTLoop(config, attn_fn=attn_fn)
        # Rotary embeddings
        head_dim = config.n_embd // config.n_head
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Block weights (single shared block inside ACTLoop)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        block = self.act_loop.block
        torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
        torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
        torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
        torch.nn.init.zeros_(block.attn.c_proj.weight)
        torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
        torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # VE gate (exists due to has_ve but never used — init to zero)
        if block.attn.ve_gate is not None:
            torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # AttnRes: W_q zero-init (Kimi approach)
        torch.nn.init.zeros_(self.act_loop.attn_res.W_q.weight)
        # W_halt: weight zero, bias -3.0
        torch.nn.init.zeros_(self.act_loop.W_halt.weight)
        torch.nn.init.constant_(self.act_loop.W_halt.bias, -3.0)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        block_params = sum(p.numel() for p in self.act_loop.block.parameters())
        attn_res_params = sum(p.numel() for p in self.act_loop.attn_res.parameters())
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        per_step = 6 * (block_params + attn_res_params) + 12 * h * q * t
        return per_step * self.config.max_steps

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        act_loop_params = sum(p.numel() for p in self.act_loop.parameters())
        total = wte + lm_head + act_loop_params
        return {
            "wte": wte,
            "lm_head": lm_head,
            "act_loop": act_loop_params,
            "total": total,
        }

    def setup_optimizer(
        self,
        unembedding_lr=0.004,
        embedding_lr=0.2,
        matrix_lr=0.02,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    ):
        from experiment.cuda.optimizer import MuonAdamW

        model_dim = self.config.n_embd
        # Matrix params: block weights + AttnRes W_q (all go to Muon)
        matrix_params = list(self.act_loop.block.parameters()) + list(self.act_loop.attn_res.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        halt_params = list(self.act_loop.W_halt.parameters())

        assert len(list(self.parameters())) == (
            len(matrix_params)
            + len(embedding_params)
            + len(lm_head_params)
            + len(halt_params)
        )
        # Scale LR proportional to 1/sqrt(dmodel) (tuned at 768 dim)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind="adamw", params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=embedding_params, lr=embedding_lr * dmodel_lr_scale,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=halt_params, lr=scalar_lr,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind="muon", params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, reduction="mean", progress=0.0):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self.transformer.wte(idx)
        h_0 = norm(x)
        window_size = (self.config.sequence_len, 0)

        H_final, ponder_cost, expected_steps = self.act_loop(h_0, idx, cos_sin, window_size)
        self.act_loop._expected_steps = expected_steps.detach()

        x = norm(H_final)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            task_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=reduction,
            )
            from experiment.config import get_tau
            tau = get_tau(progress, self.config.tau_max)
            total_loss = task_loss + tau * ponder_cost
            return total_loss
        return logits
```

Also remove the `has_ve` function import/usage check — it stays in the file (used internally by `CausalSelfAttention`) but is no longer referenced by `GPT`. Remove `_compute_window_sizes` since it's no longer used.

- [ ] **Step 4: Run new GPT tests to verify they pass**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/test_act.py -v`

Expected: All tests in test_act.py PASS (AttnRes + ACTLoop + ACTGPT + ACTMiniTraining).

- [ ] **Step 5: Commit**

```bash
git add experiment/cuda/model.py experiment/cuda/tests/test_act.py
git commit -m "feat(model): rewrite GPT with ACTLoop replacing multi-block stack"
```

---

### Task 5: Update Test Infrastructure

**Files:**
- Modify: `experiment/cuda/tests/conftest.py`
- Modify: `experiment/cuda/tests/test_model.py`
- Modify: `experiment/cuda/tests/test_integration.py`
- Modify: `experiment/cuda/tests/test_regression.py`

- [ ] **Step 1: Update conftest.py**

Update imports in `conftest.py` to include new modules:

```python
from experiment.cuda.model import (
    GPT, norm, has_ve, apply_rotary_emb,
    CausalSelfAttention, MLP, Block,
    AttnRes, ACTLoop,
)
from experiment.config import (
    GPTConfig,
    get_lr_multiplier, get_muon_momentum, get_weight_decay, get_tau,
    MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS,
)
```

Add to `_make_train_mod()`:
```python
mod.AttnRes = AttnRes
mod.ACTLoop = ACTLoop
mod.get_tau = get_tau
```

Update `tiny_config` fixture to use ACT model:

```python
@pytest.fixture
def tiny_config(train_mod):
    """A minimal ACT GPTConfig for fast testing."""
    return train_mod.GPTConfig(
        sequence_len=64,
        vocab_size=256,
        n_layer=1,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
        max_steps=4,
        tau_max=0.01,
    )
```

Update `small_config` fixture similarly:

```python
@pytest.fixture
def small_config(train_mod):
    """A slightly larger ACT config for testing."""
    return train_mod.GPTConfig(
        sequence_len=64,
        vocab_size=256,
        n_layer=1,
        n_head=4,
        n_kv_head=4,
        n_embd=64,
        max_steps=4,
        tau_max=0.01,
    )
```

- [ ] **Step 2: Update test_model.py — remove broken tests**

Remove these tests that reference removed features:
- `TestGPT.test_window_sizes_computed`
- `TestGPT.test_window_pattern_sl`
- `TestGPT.test_resid_and_x0_lambdas`
- `TestGPT.test_init_weights_sets_x0_lambdas`
- `TestGPT.test_init_weights_sets_resid_lambdas`
- `TestGPT.test_value_embeds_count`

Update `TestGPT.test_init_weights_zeros_projections` — single block only:

```python
def test_init_weights_zeros_projections(self, train_mod, tiny_config):
    """init_weights should zero out c_proj weights in the shared block."""
    model = train_mod.GPT(tiny_config)
    model.init_weights()
    model.float()
    block = model.act_loop.block
    assert torch.allclose(
        block.attn.c_proj.weight,
        torch.zeros_like(block.attn.c_proj.weight)
    )
    assert torch.allclose(
        block.mlp.c_proj.weight,
        torch.zeros_like(block.mlp.c_proj.weight)
    )
```

Update `TestGPT.test_num_scaling_params` — new keys:

```python
def test_num_scaling_params(self, tiny_model):
    """num_scaling_params() should return a dict with expected keys."""
    counts = tiny_model.num_scaling_params()
    expected_keys = {'wte', 'lm_head', 'act_loop', 'total'}
    assert set(counts.keys()) == expected_keys
    assert counts['total'] > 0
    assert counts['total'] == counts['wte'] + counts['lm_head'] + counts['act_loop']
```

Update `TestGPT.test_rotary_embeddings_shape` — unchanged logic, just verify it still works with ACT model.

- [ ] **Step 3: Update test_integration.py**

Update `TestMiniTrainingLoop.test_training_3_steps` — add `progress` arg:

```python
def test_training_3_steps(self, train_mod, tiny_config):
    model = train_mod.GPT(tiny_config)
    model.init_weights()
    model.float()
    optimizer = model.setup_optimizer(
        embedding_lr=0.01, unembedding_lr=0.001,
        matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
    )
    B, T = 4, 16
    torch.manual_seed(42)
    idx = torch.randint(0, tiny_config.vocab_size, (B, T))
    targets = torch.randint(0, tiny_config.vocab_size, (B, T))
    losses = []
    for step in range(3):
        model.zero_grad(set_to_none=True)
        loss = model(idx, targets, progress=0.0)
        assert torch.isfinite(loss).item(), f"Loss is not finite at step {step}"
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    assert all(l > 0 for l in losses)
    assert losses[-1] < losses[0] * 10, f"Loss exploded: {losses}"
```

Similarly update `test_training_10_steps_loss_decreases` and `test_deterministic_with_seed` to pass `progress=0.0`.

Update `TestBuildModelConfig.test_depth_8_n_layer`:

```python
def test_depth_8_n_layer(self):
    """n_layer should always be 1 (single shared block)."""
    from experiment.config import build_model_config
    cfg = build_model_config(depth=8, vocab_size=32768)
    assert cfg.n_layer == 1
```

Update `TestBuildModelConfig.test_model_dim_aligned_to_head_dim` — `build_model_config` no longer takes `window_pattern`:

```python
def test_model_dim_aligned_to_head_dim(self):
    from experiment.config import build_model_config
    for depth in [4, 6, 8, 12]:
        cfg = build_model_config(depth=depth, vocab_size=32768, head_dim=128)
        assert cfg.n_embd % 128 == 0
        assert cfg.n_head >= 1
```

Update `TestNewImportPaths.test_config_constants_from_experiment` if `TIME_BUDGET` changed (currently 300 in test, 30 in config — this test is already failing; fix it to use the actual value).

- [ ] **Step 4: Update test_regression.py**

The regression tests need new golden values. Update `TINY_CONFIG_KWARGS` to include ACT fields:

```python
TINY_CONFIG_KWARGS = dict(
    sequence_len=64,
    vocab_size=256,
    n_layer=1,
    n_head=2,
    n_kv_head=2,
    n_embd=64,
    max_steps=4,
    tau_max=0.01,
)
```

The golden values (param count, param names, param shapes, loss, training losses, num_scaling_params, estimate_flops, window_sizes) **all need to be recomputed**. Follow this process:

1. Temporarily comment out the golden-value assertion tests
2. Run the `_make_model()` helper to create a model
3. Print new param names, shapes, count, flops, num_scaling_params
4. Run forward pass and 3 training steps to get new golden loss values
5. Update all `GOLDEN_*` constants

Remove these constants/tests entirely (features no longer exist):
- `GOLDEN_WINDOW_SIZES` and `test_window_sizes`
- References to `resid_lambdas`, `x0_lambdas`, `value_embeds` in golden param names/shapes

Update `GOLDEN_CONFIG_DEFAULTS` to include new fields:

```python
GOLDEN_CONFIG_DEFAULTS = dict(
    sequence_len=2048,
    vocab_size=32768,
    n_layer=12,
    n_head=6,
    n_kv_head=6,
    n_embd=768,
    window_pattern="SSSL",
    max_steps=8,
    tau_max=0.01,
)
```

Update `TestGPTConfigRegression.test_defaults` to check `max_steps` and `tau_max`.

Update `TestForwardPassRegression` — forward now accepts `progress`:
```python
loss = model(idx, targets, progress=0.0)
```

Update `TestTrainingStepRegression._run_training_steps` similarly.

**Important:** Golden values must be captured by running the model once and recording outputs. Steps:

```bash
cd /Users/yianni/Projects/autoresearch
python -c "
import torch
from experiment.config import GPTConfig
from experiment.cuda.model import GPT

TINY_CONFIG_KWARGS = dict(
    sequence_len=64, vocab_size=256, n_layer=1,
    n_head=2, n_kv_head=2, n_embd=64, max_steps=4, tau_max=0.01,
)
torch.manual_seed(42)
config = GPTConfig(**TINY_CONFIG_KWARGS)
model = GPT(config); model.init_weights(); model.float()
print('PARAM_COUNT =', sum(p.numel() for p in model.parameters()))
print('PARAM_NAMES =', sorted([n for n, _ in model.named_parameters()]))
print('PARAM_SHAPES =', {n: tuple(p.shape) for n, p in model.named_parameters()})
print('NUM_SCALING =', model.num_scaling_params())
print('FLOPS =', model.estimate_flops())

torch.manual_seed(1042)
idx = torch.randint(0, 256, (2, 16))
targets = torch.randint(0, 256, (2, 16))
loss = model(idx, targets, progress=0.0)
print('LOSS =', repr(loss.item()))

optimizer = model.setup_optimizer(embedding_lr=0.01, unembedding_lr=0.001, matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0)
losses = []
for step in range(3):
    idx2, targets2 = idx, targets  # same data each step
    model.zero_grad(set_to_none=True)
    loss = model(idx2, targets2, progress=0.0)
    losses.append(loss.item())
    loss.backward()
    optimizer.step()
print('TRAINING_LOSSES =', losses)
"
```

Replace all `GOLDEN_*` constants with the captured values.

- [ ] **Step 5: Run all tests**

Run: `cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/ -v 2>&1 | tail -40`

Expected: All tests PASS.

- [ ] **Step 6: Commit**

```bash
git add experiment/cuda/tests/
git commit -m "test: update test suite for ACT architecture"
```

---

### Task 6: Training Loop Changes

**Files:**
- Modify: `experiment/cuda/training_loop.py`

- [ ] **Step 1: Update hyperparameter constants**

In `experiment/cuda/training_loop.py`, replace:

```python
# Remove:
WINDOW_PATTERN = "SSSL"

# Add:
MAX_STEPS = 8
TAU_MAX = 0.01
```

- [ ] **Step 2: Update build_model_config call**

Replace:
```python
config = build_model_config(DEPTH, vocab_size, ASPECT_RATIO, HEAD_DIM, WINDOW_PATTERN)
```

With:
```python
config = build_model_config(
    DEPTH, vocab_size,
    max_steps=MAX_STEPS, tau_max=TAU_MAX,
    aspect_ratio=ASPECT_RATIO, head_dim=HEAD_DIM,
)
```

- [ ] **Step 3: Move progress computation before forward pass**

Move the `progress` computation so it's available for `model.forward()`. Change the training loop body from:

```python
while True:
    backend.synchronize()
    t0 = time.time()
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y)
        ...

    progress = min(total_training_time / TIME_BUDGET, 1.0)
```

To:

```python
while True:
    backend.synchronize()
    t0 = time.time()

    progress = min(total_training_time / TIME_BUDGET, 1.0)

    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y, progress=progress)
        ...
```

- [ ] **Step 4: Add expected_steps logging**

After the forward/backward loop, retrieve expected_steps for logging. Add after the optimizer step:

```python
# Access expected_steps from ACTLoop (works with or without torch.compile)
raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
expected_steps_f = raw_model.act_loop._expected_steps.item()
```

Update the print statement to include expected_steps:

```python
print(
    f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
    f"steps: {expected_steps_f:.1f}/{MAX_STEPS} | "
    f"lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
    f"mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ",
    end="",
    flush=True,
)
```

Also add expected_steps to final output:

```python
print(f"avg_steps:        {expected_steps_f:.1f}/{MAX_STEPS}")
```

- [ ] **Step 5: Update estimate_flops usage**

The `estimate_flops` method now accounts for `max_steps` internally, so the `num_flops_per_token` variable and MFU calculation work unchanged.

Update the final depth print to include max_steps:

```python
print(f"depth:            {DEPTH}")
print(f"max_steps:        {MAX_STEPS}")
```

- [ ] **Step 6: Commit**

```bash
git add experiment/cuda/training_loop.py
git commit -m "feat(training): pass progress for ACT tau schedule, log expected_steps"
```

---

## Verification

After all tasks are complete, run the full test suite:

```bash
cd /Users/yianni/Projects/autoresearch && python -m pytest experiment/cuda/tests/ -v
```

All tests should pass. Key behaviors to verify:
- Config: `GPTConfig` has 9 fields, `build_model_config` sets `n_layer=1`, `get_tau` schedule is correct
- AttnRes: pass-through with single history, uniform attention with zero W_q
- ACTLoop: returns 3 values, expected_steps in [1, max_steps], gradients flow
- GPT: no old attributes, forward works with/without targets, ponder cost included with tau > 0
- Training: loss decreases over 10 steps, deterministic with seed
- Training loop: progress passed to model, expected_steps logged
