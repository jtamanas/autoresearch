"""Tests for ACT + AttnRes architecture modules."""

import math

import pytest
import torch
import torch.nn.functional as F

from experiment.config import GPTConfig
from experiment.cuda.model import AttnRes, ACTLoop, Block, GPT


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

    def test_multiple_history_entries(self, config):
        """AttnRes should handle 3+ history entries."""
        attn_res = AttnRes(config)
        torch.nn.init.zeros_(attn_res.W_q.weight)
        states = [torch.randn(1, 4, config.n_embd) for _ in range(4)]
        x_k = attn_res(states[-1], states)
        # With zero W_q, should be uniform average of all 4
        expected = sum(states) / 4
        assert torch.allclose(x_k, expected, atol=1e-5)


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
        # Set halt bias very high so sigmoid ~ 1.0, halting at step 1
        torch.nn.init.constant_(loop.W_halt.bias, 10.0)
        torch.nn.init.zeros_(loop.W_halt.weight)
        h_0 = torch.randn(1, 8, config.n_embd)
        _, _, expected_steps = loop(h_0, None, cos_sin, (config.sequence_len, 0))
        # With sigmoid(10) ~ 1.0, nearly all probability on step 1
        assert expected_steps.item() < 1.5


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
