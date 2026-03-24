"""
test_integration.py -- Integration tests for the autoresearch training pipeline.

Same tests as tests/test_integration.py but importing from new locations via conftest.
Tests end-to-end forward+backward passes and mini training loops using tiny models on CPU.
"""

import math

import pytest
import torch
import torch.nn.functional as F


class TestForwardBackward:
    """Test that forward and backward passes work without error."""

    def test_forward_backward_no_error(self, tiny_model, tiny_config):
        """A forward + backward pass should complete without error."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))

        loss = tiny_model(idx, targets, progress=0.0)
        loss.backward()

        has_grad = any(p.grad is not None for p in tiny_model.parameters())
        assert has_grad

    def test_gradient_shapes_match_params(self, tiny_model, tiny_config):
        """All gradients should match their parameter shapes."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))

        loss = tiny_model(idx, targets, progress=0.0)
        loss.backward()

        for name, p in tiny_model.named_parameters():
            if p.grad is not None:
                assert p.grad.shape == p.shape, f"Grad shape mismatch for {name}"

    def test_loss_is_finite(self, tiny_model, tiny_config):
        """Loss should be finite (not NaN or inf)."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))

        loss = tiny_model(idx, targets, progress=0.0)
        assert torch.isfinite(loss).item()

    def test_initial_loss_near_random(self, tiny_model, tiny_config):
        """Initial loss should be near -ln(1/vocab_size) = ln(vocab_size)."""
        B, T = 4, 32
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))

        loss = tiny_model(idx, targets, progress=0.0)
        expected = math.log(tiny_config.vocab_size)
        # Should be within 2x of random guess (softcap may reduce it)
        assert loss.item() < expected * 2
        assert loss.item() > 0


class TestMiniTrainingLoop:
    """Test a minimal training loop."""

    def test_training_3_steps(self, train_mod, tiny_config):
        """Training for 3 steps should not crash and loss should not explode."""
        model = train_mod.GPT(tiny_config)
        model.init_weights()
        model.float()

        optimizer = model.setup_optimizer(
            embedding_lr=0.01,
            unembedding_lr=0.001,
            matrix_lr=0.01,
            scalar_lr=0.01,
            weight_decay=0.0,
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

    def test_training_10_steps_loss_decreases(self, train_mod):
        """Training for 10 steps with tiny model should show loss decrease."""
        config = train_mod.GPTConfig(
            sequence_len=32,
            vocab_size=64,
            n_layer=1,
            n_head=2,
            n_kv_head=2,
            n_embd=32,
            max_steps=4,
            tau_max=0.01,
        )
        model = train_mod.GPT(config)
        model.init_weights()
        model.float()

        optimizer = model.setup_optimizer(
            embedding_lr=0.01,
            unembedding_lr=0.001,
            matrix_lr=0.01,
            scalar_lr=0.01,
            weight_decay=0.0,
        )

        B, T = 8, 16
        torch.manual_seed(123)
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = idx.clone()

        losses = []
        for step in range(10):
            model.zero_grad(set_to_none=True)
            loss = model(idx, targets, progress=0.0)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        assert losses[-1] < losses[0], (
            f"Loss did not decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"
        )

    def test_deterministic_with_seed(self, train_mod, tiny_config):
        """Two training runs with the same seed should produce identical results."""
        def run_once(seed):
            torch.manual_seed(seed)
            model = train_mod.GPT(tiny_config)
            model.init_weights()
            model.float()
            optimizer = model.setup_optimizer(
                embedding_lr=0.01,
                unembedding_lr=0.001,
                matrix_lr=0.01,
                scalar_lr=0.01,
                weight_decay=0.0,
            )

            B, T = 2, 8
            torch.manual_seed(seed + 1000)
            idx = torch.randint(0, tiny_config.vocab_size, (B, T))
            targets = torch.randint(0, tiny_config.vocab_size, (B, T))

            model.zero_grad(set_to_none=True)
            loss = model(idx, targets, progress=0.0)
            loss.backward()
            optimizer.step()
            return loss.item()

        loss1 = run_once(42)
        loss2 = run_once(42)
        assert loss1 == loss2, (
            f"Non-deterministic: {loss1} vs {loss2}, diff={abs(loss1 - loss2)}"
        )


class TestScheduleFunctions:
    """Test LR schedule and momentum functions from experiment.config."""

    def test_lr_warmup(self):
        """LR multiplier should be 0 at start and 1 at end of warmup."""
        from experiment.config import get_lr_multiplier

        assert get_lr_multiplier(0.0, warmup_ratio=0.1) == pytest.approx(0.0, abs=1e-6)
        assert get_lr_multiplier(0.1, warmup_ratio=0.1) == pytest.approx(1.0, abs=1e-6)
        assert get_lr_multiplier(0.3, warmup_ratio=0.1) == 1.0

    def test_lr_warmdown(self):
        """LR multiplier should decrease during warmdown phase."""
        from experiment.config import get_lr_multiplier

        assert get_lr_multiplier(0.5) == pytest.approx(1.0, abs=1e-6)
        assert get_lr_multiplier(0.75) == pytest.approx(0.5, abs=1e-6)
        assert get_lr_multiplier(1.0) == pytest.approx(0.0, abs=1e-6)

    def test_muon_momentum_schedule(self):
        """Muon momentum should ramp from 0.85 to 0.95 over 300 steps."""
        from experiment.config import get_muon_momentum

        assert get_muon_momentum(0) == pytest.approx(0.85)
        assert get_muon_momentum(300) == pytest.approx(0.95)
        assert get_muon_momentum(600) == pytest.approx(0.95)
        assert 0.85 < get_muon_momentum(150) < 0.95

    def test_weight_decay_schedule(self):
        """Weight decay should linearly decrease to 0 at progress=1."""
        from experiment.config import get_weight_decay

        assert get_weight_decay(0.0, base_wd=0.2) == pytest.approx(0.2)
        assert get_weight_decay(0.5, base_wd=0.2) == pytest.approx(0.1)
        assert get_weight_decay(1.0, base_wd=0.2) == pytest.approx(0.0)


class TestBuildModelConfig:
    """Test the build_model_config function from experiment.config."""

    def test_model_dim_aligned_to_head_dim(self):
        """Model dim should be aligned to HEAD_DIM."""
        from experiment.config import build_model_config
        for depth in [4, 6, 8, 12]:
            cfg = build_model_config(depth=depth, vocab_size=32768, head_dim=128)
            assert cfg.n_embd % 128 == 0
            assert cfg.n_head >= 1

    def test_config_for_depth_8(self):
        """Depth 8 with aspect_ratio=64 and head_dim=128 should give specific values."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=32768, aspect_ratio=64, head_dim=128)
        assert cfg.n_embd == 512
        assert cfg.n_head == 4


# ---------------------------------------------------------------------------
# Import path integration test
# ---------------------------------------------------------------------------

class TestNewImportPaths:
    """Verify the entire new import chain works end-to-end."""

    def test_model_from_experiment_cuda(self):
        from experiment.cuda.model import GPT
        from experiment.config import GPTConfig
        cfg = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256, max_steps=4, tau_max=0.01)
        model = GPT(cfg)
        model.init_weights()
        model.float()
        idx = torch.randint(0, 256, (1, 8))
        logits = model(idx)
        assert logits.shape == (1, 8, 256)

    def test_optimizer_from_experiment_cuda(self):
        from experiment.cuda.model import GPT
        from experiment.cuda.optimizer import MuonAdamW
        from experiment.config import GPTConfig
        cfg = GPTConfig(n_layer=1, n_head=2, n_kv_head=2, n_embd=64, vocab_size=256, max_steps=4, tau_max=0.01)
        model = GPT(cfg)
        model.init_weights()
        model.float()
        opt = model.setup_optimizer()
        assert isinstance(opt, MuonAdamW)

    def test_config_constants_from_experiment(self):
        from experiment.config import MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS
        assert MAX_SEQ_LEN == 2048
        assert TIME_BUDGET == 300
        assert EVAL_TOKENS == 40 * 524288
