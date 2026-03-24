"""
test_model.py -- Model architecture tests for GPT and its components.

Same tests as tests/test_model.py but importing from new locations via conftest.
Tests the experiment.cuda.model module: GPTConfig, norm, has_ve,
apply_rotary_emb, CausalSelfAttention, MLP, Block, GPT.
"""

import pytest
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# GPTConfig Tests
# ---------------------------------------------------------------------------

class TestGPTConfig:
    def test_defaults_are_sane(self, train_mod):
        """Default config should have reasonable values."""
        config = train_mod.GPTConfig()
        assert config.sequence_len == 2048
        assert config.vocab_size == 32768
        assert config.n_layer == 12
        assert config.n_head == 6
        assert config.n_kv_head == 6
        assert config.n_embd == 768
        assert config.window_pattern == "SSSL"

    def test_custom_config(self, train_mod):
        """Custom config values should override defaults."""
        config = train_mod.GPTConfig(
            sequence_len=512, vocab_size=1024,
            n_layer=4, n_head=4, n_kv_head=2, n_embd=256,
            window_pattern="SL",
        )
        assert config.sequence_len == 512
        assert config.vocab_size == 1024
        assert config.n_layer == 4
        assert config.n_head == 4
        assert config.n_kv_head == 2
        assert config.n_embd == 256

    def test_n_embd_divisible_by_n_head(self, train_mod):
        """n_embd must be divisible by n_head for head_dim calculation."""
        config = train_mod.GPTConfig(n_embd=768, n_head=6)
        assert config.n_embd % config.n_head == 0

    def test_n_kv_head_divides_n_head(self, train_mod):
        """n_kv_head must divide n_head for GQA."""
        config = train_mod.GPTConfig(n_head=6, n_kv_head=6)
        assert config.n_head % config.n_kv_head == 0


# ---------------------------------------------------------------------------
# Utility Function Tests
# ---------------------------------------------------------------------------

class TestNorm:
    def test_rms_norm_output_shape(self, train_mod):
        """norm() should preserve input shape."""
        x = torch.randn(2, 4, 8)
        y = train_mod.norm(x)
        assert y.shape == x.shape

    def test_rms_norm_normalizes(self, train_mod):
        """Output should have roughly unit RMS along last dim."""
        x = torch.randn(2, 4, 64) * 10
        y = train_mod.norm(x)
        rms = (y ** 2).mean(dim=-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)


class TestHasVe:
    def test_alternating_pattern(self, train_mod):
        """has_ve should alternate, with last layer always included."""
        n_layer = 6
        results = [train_mod.has_ve(i, n_layer) for i in range(n_layer)]
        assert results[-1] is True
        for i in range(n_layer - 1):
            assert results[i] != results[i + 1]

    def test_last_layer_always_has_ve(self, train_mod):
        """Last layer should always have value embedding."""
        for n_layer in [2, 3, 4, 5, 8, 12]:
            assert train_mod.has_ve(n_layer - 1, n_layer) is True

    def test_odd_even_layers(self, train_mod):
        """Verify the parity logic matches the implementation."""
        for n_layer in [4, 5, 6, 7]:
            target_parity = (n_layer - 1) % 2
            for i in range(n_layer):
                expected = (i % 2 == target_parity)
                assert train_mod.has_ve(i, n_layer) == expected


class TestApplyRotaryEmb:
    def test_output_shape(self, train_mod):
        """apply_rotary_emb should preserve shape."""
        B, T, H, D = 2, 8, 4, 16
        x = torch.randn(B, T, H, D)
        cos = torch.randn(1, T, 1, D // 2)
        sin = torch.randn(1, T, 1, D // 2)
        y = train_mod.apply_rotary_emb(x, cos, sin)
        assert y.shape == x.shape

    def test_requires_4d_input(self, train_mod):
        """Should require 4D input."""
        x = torch.randn(2, 8, 16)  # 3D
        cos = torch.randn(1, 8, 1, 8)
        sin = torch.randn(1, 8, 1, 8)
        with pytest.raises(AssertionError):
            train_mod.apply_rotary_emb(x, cos, sin)

    def test_preserves_norm(self, train_mod):
        """Rotary embeddings preserve vector norms (they are rotations)."""
        B, T, H, D = 1, 4, 2, 8
        x = torch.randn(B, T, H, D)
        freqs = torch.randn(1, T, 1, D // 2)
        cos = freqs.cos()
        sin = freqs.sin()
        y = train_mod.apply_rotary_emb(x, cos, sin)
        x_norm = x.norm(dim=-1)
        y_norm = y.norm(dim=-1)
        assert torch.allclose(x_norm, y_norm, atol=1e-5)


# ---------------------------------------------------------------------------
# Model Component Tests
# ---------------------------------------------------------------------------

class TestMLP:
    def test_output_shape(self, train_mod, tiny_config):
        """MLP should preserve (B, T, n_embd) shape."""
        mlp = train_mod.MLP(tiny_config)
        x = torch.randn(2, 8, tiny_config.n_embd)
        y = mlp(x)
        assert y.shape == x.shape

    def test_hidden_dim_is_4x(self, train_mod, tiny_config):
        """Hidden dimension should be 4 * n_embd."""
        mlp = train_mod.MLP(tiny_config)
        assert mlp.c_fc.out_features == 4 * tiny_config.n_embd
        assert mlp.c_proj.in_features == 4 * tiny_config.n_embd

    def test_no_bias(self, train_mod, tiny_config):
        """MLP layers should have no bias."""
        mlp = train_mod.MLP(tiny_config)
        assert mlp.c_fc.bias is None
        assert mlp.c_proj.bias is None

    def test_relu_squared_activation(self, train_mod, tiny_config):
        """MLP should use ReLU squared (relu(x)^2) activation."""
        mlp = train_mod.MLP(tiny_config)
        x = torch.randn(1, 1, tiny_config.n_embd)
        h = mlp.c_fc(x)
        h_act = F.relu(h).square()
        expected = mlp.c_proj(h_act)
        actual = mlp(x)
        assert torch.allclose(actual, expected, atol=1e-6)


class TestCausalSelfAttention:
    """Tests using the CPU-patched attention (fa3 replaced with SDPA)."""

    def test_output_shape(self, train_mod, tiny_config):
        """Attention should produce (B, T, n_embd) output."""
        attn = train_mod.CausalSelfAttention(tiny_config, layer_idx=0)
        B, T = 2, 8
        x = torch.randn(B, T, tiny_config.n_embd)
        head_dim = tiny_config.n_embd // tiny_config.n_head
        cos = torch.randn(1, T, 1, head_dim // 2)
        sin = torch.randn(1, T, 1, head_dim // 2)
        y = attn(x, ve=None, cos_sin=(cos, sin), window_size=(T, 0))
        assert y.shape == (B, T, tiny_config.n_embd)

    def test_with_value_embedding(self, train_mod, tiny_config):
        """Attention should accept and use value embeddings."""
        ve_layer = None
        for i in range(tiny_config.n_layer):
            if train_mod.has_ve(i, tiny_config.n_layer):
                ve_layer = i
                break
        assert ve_layer is not None
        attn = train_mod.CausalSelfAttention(tiny_config, layer_idx=ve_layer)
        assert attn.ve_gate is not None
        B, T = 2, 8
        x = torch.randn(B, T, tiny_config.n_embd)
        head_dim = tiny_config.n_embd // tiny_config.n_head
        kv_dim = tiny_config.n_kv_head * head_dim
        ve = torch.randn(B, T, kv_dim)
        cos = torch.randn(1, T, 1, head_dim // 2)
        sin = torch.randn(1, T, 1, head_dim // 2)
        y = attn(x, ve=ve, cos_sin=(cos, sin), window_size=(T, 0))
        assert y.shape == (B, T, tiny_config.n_embd)

    def test_no_bias(self, train_mod, tiny_config):
        """All attention linear layers should have no bias."""
        attn = train_mod.CausalSelfAttention(tiny_config, layer_idx=0)
        assert attn.c_q.bias is None
        assert attn.c_k.bias is None
        assert attn.c_v.bias is None
        assert attn.c_proj.bias is None

    def test_ve_gate_alternates(self, train_mod, tiny_config):
        """VE gate should exist on alternating layers."""
        for i in range(tiny_config.n_layer):
            attn = train_mod.CausalSelfAttention(tiny_config, layer_idx=i)
            if train_mod.has_ve(i, tiny_config.n_layer):
                assert attn.ve_gate is not None
            else:
                assert attn.ve_gate is None

    def test_ve_gate_channels(self, train_mod):
        """VE gate uses first 32 channels of input."""
        cfg = train_mod.GPTConfig(n_embd=64, n_head=4, n_kv_head=4, n_layer=4)
        for i in range(cfg.n_layer):
            if train_mod.has_ve(i, cfg.n_layer):
                attn = train_mod.CausalSelfAttention(cfg, layer_idx=i)
                assert attn.ve_gate.in_features == 32
                assert attn.ve_gate.out_features == cfg.n_kv_head
                break

    def test_gqa_dimensions(self, train_mod):
        """Test grouped-query attention dimensions (n_kv_head < n_head)."""
        cfg = train_mod.GPTConfig(n_embd=64, n_head=4, n_kv_head=2, n_layer=2)
        attn = train_mod.CausalSelfAttention(cfg, layer_idx=0)
        head_dim = 64 // 4  # 16
        assert attn.c_q.out_features == 4 * head_dim
        assert attn.c_k.out_features == 2 * head_dim
        assert attn.c_v.out_features == 2 * head_dim


class TestBlock:
    def test_output_shape(self, train_mod, tiny_config):
        """Block should preserve (B, T, n_embd) shape."""
        block = train_mod.Block(tiny_config, layer_idx=0)
        B, T = 2, 8
        x = torch.randn(B, T, tiny_config.n_embd)
        head_dim = tiny_config.n_embd // tiny_config.n_head
        cos = torch.randn(1, T, 1, head_dim // 2)
        sin = torch.randn(1, T, 1, head_dim // 2)
        y = block(x, ve=None, cos_sin=(cos, sin), window_size=(T, 0))
        assert y.shape == x.shape

    def test_residual_connection(self, train_mod, tiny_config):
        """Block should add (not replace) attention and MLP outputs."""
        block = train_mod.Block(tiny_config, layer_idx=0)
        B, T = 1, 4
        x = torch.randn(B, T, tiny_config.n_embd)
        head_dim = tiny_config.n_embd // tiny_config.n_head
        cos = torch.randn(1, T, 1, head_dim // 2)
        sin = torch.randn(1, T, 1, head_dim // 2)
        y = block(x, ve=None, cos_sin=(cos, sin), window_size=(T, 0))
        assert not torch.allclose(y, x, atol=1e-6)


# ---------------------------------------------------------------------------
# GPT Model Tests
# ---------------------------------------------------------------------------

class TestGPT:
    def test_instantiation(self, train_mod, tiny_config):
        """GPT model should instantiate without error."""
        model = train_mod.GPT(tiny_config)
        assert model is not None

    def test_forward_output_shape_logits(self, tiny_model, tiny_config):
        """Forward pass without targets should return logits (B, T, vocab_size)."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.shape == (B, T, tiny_config.vocab_size)

    def test_forward_output_shape_loss(self, tiny_model, tiny_config):
        """Forward pass with targets should return scalar loss."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets)
        assert loss.shape == ()
        assert loss.dtype == torch.float32

    def test_forward_loss_reduction_none(self, tiny_model, tiny_config):
        """Forward pass with reduction='none' should return per-token losses."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        targets = torch.randint(0, tiny_config.vocab_size, (B, T))
        loss = tiny_model(idx, targets, reduction='none')
        assert loss.shape == (B * T,)

    def test_parameter_count_positive(self, tiny_model):
        """Model should have a positive number of parameters."""
        total = sum(p.numel() for p in tiny_model.parameters())
        assert total > 0

    def test_parameter_count_reasonable(self, tiny_model):
        """Tiny model should have a reasonable number of params."""
        total = sum(p.numel() for p in tiny_model.parameters())
        assert total > 1000
        assert total < 10_000_000

    def test_num_scaling_params(self, tiny_model):
        """num_scaling_params() should return a dict with expected keys."""
        counts = tiny_model.num_scaling_params()
        expected_keys = {'wte', 'value_embeds', 'lm_head',
                         'transformer_matrices', 'scalars', 'total'}
        assert set(counts.keys()) == expected_keys
        assert counts['total'] > 0
        assert counts['total'] == (counts['wte'] + counts['value_embeds'] +
                                    counts['lm_head'] + counts['transformer_matrices'] +
                                    counts['scalars'])

    def test_estimate_flops_positive(self, tiny_model):
        """estimate_flops() should return a positive number."""
        flops = tiny_model.estimate_flops()
        assert flops > 0

    def test_window_sizes_computed(self, tiny_model, tiny_config):
        """Window sizes should be computed for each layer."""
        assert len(tiny_model.window_sizes) == tiny_config.n_layer
        assert tiny_model.window_sizes[-1][0] == tiny_config.sequence_len

    def test_window_pattern_sl(self, train_mod):
        """SL pattern should alternate short and long windows."""
        config = train_mod.GPTConfig(
            sequence_len=128, vocab_size=256,
            n_layer=4, n_head=2, n_kv_head=2, n_embd=64,
            window_pattern="SL",
        )
        model = train_mod.GPT(config)
        short = config.sequence_len // 2
        long = config.sequence_len
        assert model.window_sizes[0][0] == short
        assert model.window_sizes[1][0] == long
        assert model.window_sizes[2][0] == short
        assert model.window_sizes[3][0] == long  # last layer forced to L

    def test_rotary_embeddings_shape(self, tiny_model, tiny_config):
        """Rotary embeddings should have correct shape."""
        head_dim = tiny_config.n_embd // tiny_config.n_head
        expected_len = tiny_config.sequence_len * 10
        assert tiny_model.cos.shape == (1, expected_len, 1, head_dim // 2)
        assert tiny_model.sin.shape == (1, expected_len, 1, head_dim // 2)

    def test_value_embeds_count(self, tiny_model, train_mod, tiny_config):
        """Value embeddings should exist for layers where has_ve is True."""
        expected_count = sum(
            1 for i in range(tiny_config.n_layer)
            if train_mod.has_ve(i, tiny_config.n_layer)
        )
        assert len(tiny_model.value_embeds) == expected_count

    def test_softcap_applied(self, tiny_model, tiny_config):
        """Logits should be softcapped to [-15, 15]."""
        B, T = 2, 16
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.max().item() <= 15.0 + 1e-5
        assert logits.min().item() >= -15.0 - 1e-5

    def test_logits_are_float32(self, tiny_model, tiny_config):
        """Logits should always be float32 regardless of model dtype."""
        B, T = 1, 8
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.dtype == torch.float32

    def test_resid_and_x0_lambdas(self, tiny_model, tiny_config):
        """Model should have resid_lambdas and x0_lambdas parameters."""
        assert tiny_model.resid_lambdas.shape == (tiny_config.n_layer,)
        assert tiny_model.x0_lambdas.shape == (tiny_config.n_layer,)

    def test_init_weights_sets_x0_lambdas(self, tiny_model):
        """After init_weights, x0_lambdas should be 0.1."""
        assert torch.allclose(
            tiny_model.x0_lambdas.float(),
            torch.full_like(tiny_model.x0_lambdas.float(), 0.1),
            atol=1e-6
        )

    def test_init_weights_sets_resid_lambdas(self, tiny_model):
        """After init_weights, resid_lambdas should be 1.0."""
        assert torch.allclose(
            tiny_model.resid_lambdas.float(),
            torch.ones_like(tiny_model.resid_lambdas.float()),
            atol=1e-6
        )

    def test_init_weights_zeros_projections(self, train_mod, tiny_config):
        """init_weights should zero out c_proj weights."""
        model = train_mod.GPT(tiny_config)
        model.init_weights()
        model.float()
        for block in model.transformer.h:
            assert torch.allclose(
                block.attn.c_proj.weight,
                torch.zeros_like(block.attn.c_proj.weight)
            )
            assert torch.allclose(
                block.mlp.c_proj.weight,
                torch.zeros_like(block.mlp.c_proj.weight)
            )

    def test_sequence_length_boundary(self, tiny_model, tiny_config):
        """Model should handle max sequence length."""
        B = 1
        T = tiny_config.sequence_len
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.shape == (B, T, tiny_config.vocab_size)

    def test_batch_independence(self, tiny_model, tiny_config):
        """Different batch elements should produce different outputs."""
        B, T = 2, 8
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        idx[1] = (idx[0] + 1) % tiny_config.vocab_size
        logits = tiny_model(idx)
        assert not torch.allclose(logits[0], logits[1])

    def test_model_on_cpu(self, tiny_model, tiny_config):
        """Model should work on CPU with standard SDPA."""
        B, T = 1, 8
        idx = torch.randint(0, tiny_config.vocab_size, (B, T))
        logits = tiny_model(idx)
        assert logits.device.type == "cpu"


# ---------------------------------------------------------------------------
# Schedule function tests (from new import paths)
# ---------------------------------------------------------------------------

class TestScheduleFunctions:
    def test_muon_momentum_start(self, train_mod):
        """At step 0, momentum should be 0.85."""
        assert train_mod.get_muon_momentum(0) == 0.85

    def test_muon_momentum_end(self, train_mod):
        """At step >= 300, momentum should be 0.95."""
        assert train_mod.get_muon_momentum(300) == 0.95
        assert train_mod.get_muon_momentum(1000) == 0.95

    def test_muon_momentum_interpolation(self, train_mod):
        """Momentum should interpolate linearly between 0.85 and 0.95."""
        mid = train_mod.get_muon_momentum(150)
        assert abs(mid - 0.9) < 1e-6
