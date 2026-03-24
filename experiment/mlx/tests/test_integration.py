"""Integration tests for MLX training pipeline."""

import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_map
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")


class TestMLXTrainingStep:
    def test_forward_backward_no_error(self):
        from experiment.config import GPTConfig
        from experiment.mlx.model import GPT

        config = GPTConfig(
            sequence_len=32, vocab_size=64, n_layer=2,
            n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL",
        )
        model = GPT(config)
        model.init_weights()
        mx.eval(model.parameters())

        B, T = 2, 16
        mx.random.seed(42)
        idx = mx.random.randint(0, config.vocab_size, (B, T))
        targets = mx.random.randint(0, config.vocab_size, (B, T))

        loss_grad_fn = nn.value_and_grad(model, lambda m, x, y: m(x, targets=y))
        loss, grads = loss_grad_fn(model, idx, targets)
        mx.eval(loss, grads)

        assert loss.shape == ()
        assert float(loss.item()) > 0

    def test_training_reduces_loss(self):
        from experiment.config import GPTConfig
        from experiment.mlx.model import GPT
        from experiment.mlx.optimizer import AdamW

        config = GPTConfig(
            sequence_len=32, vocab_size=64, n_layer=2,
            n_head=2, n_kv_head=2, n_embd=32, window_pattern="SL",
        )
        model = GPT(config)
        model.init_weights()
        mx.eval(model.parameters())

        optimizer = AdamW(
            model, unembedding_lr=0.001, embedding_lr=0.01,
            matrix_lr=0.01, weight_decay=0.0, adam_betas=(0.9, 0.999),
            scalar_lr=0.01,
        )

        mx.random.seed(42)
        B, T = 4, 16
        idx = mx.random.randint(0, config.vocab_size, (B, T))
        targets = idx  # learn identity

        loss_grad_fn = nn.value_and_grad(model, lambda m, x, y: m(x, targets=y))

        losses = []
        for _ in range(10):
            loss, grads = loss_grad_fn(model, idx, targets)
            mx.eval(loss, grads)
            losses.append(float(loss.item()))
            optimizer.update(model, grads)
            mx.eval(model.parameters(), *optimizer.state)

        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
