"""Tests for MLX GPT model conformance to shared GPTConfig contract."""

import pytest

try:
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")


@pytest.fixture
def tiny_config():
    from experiment.config import GPTConfig
    return GPTConfig(
        sequence_len=64, vocab_size=256, n_layer=2,
        n_head=2, n_kv_head=2, n_embd=64, window_pattern="SL",
    )


@pytest.fixture
def tiny_model(tiny_config):
    from experiment.mlx.model import GPT
    model = GPT(tiny_config)
    model.init_weights()
    mx.eval(model.parameters())
    return model


class TestMLXModel:
    def test_forward_logits_shape(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.shape == (B, T, tiny_config.vocab_size)

    def test_forward_loss_scalar(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        targets = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets)
        assert loss.shape == ()

    def test_forward_loss_reduction_none(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        targets = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets, reduction="none")
        assert loss.shape == (B, T)

    def test_softcap_applied(self, tiny_model, tiny_config):
        B, T = 2, 16
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert float(mx.max(logits).item()) <= 15.0 + 1e-5
        assert float(mx.min(logits).item()) >= -15.0 - 1e-5

    def test_logits_are_float32(self, tiny_model, tiny_config):
        B, T = 1, 8
        idx = mx.random.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.dtype == mx.float32

    def test_window_sizes(self, tiny_model, tiny_config):
        assert len(tiny_model.window_sizes) == tiny_config.n_layer
        assert tiny_model.window_sizes[-1] == tiny_config.sequence_len
