"""
test_config.py -- Tests for the shared experiment.config module.

Verifies that GPTConfig defaults, build_model_config, schedule functions,
and constants match the spec exactly. Written BEFORE implementation exists
to enforce the contract.
"""

import sys
import os
import math

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Import from the new location -- these must exist and be importable
# ---------------------------------------------------------------------------

class TestConfigImports:
    """Verify all expected symbols are importable from experiment.config."""

    def test_import_gptconfig(self):
        from experiment.config import GPTConfig
        assert GPTConfig is not None

    def test_import_build_model_config(self):
        from experiment.config import build_model_config
        assert callable(build_model_config)

    def test_import_get_lr_multiplier(self):
        from experiment.config import get_lr_multiplier
        assert callable(get_lr_multiplier)

    def test_import_get_muon_momentum(self):
        from experiment.config import get_muon_momentum
        assert callable(get_muon_momentum)

    def test_import_get_weight_decay(self):
        from experiment.config import get_weight_decay
        assert callable(get_weight_decay)

    def test_import_max_seq_len(self):
        from experiment.config import MAX_SEQ_LEN
        assert isinstance(MAX_SEQ_LEN, int)

    def test_import_time_budget(self):
        from experiment.config import TIME_BUDGET
        assert isinstance(TIME_BUDGET, int)

    def test_import_eval_tokens(self):
        from experiment.config import EVAL_TOKENS
        assert isinstance(EVAL_TOKENS, int)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class TestConstants:
    """Fixed constants must match the spec exactly."""

    def test_max_seq_len(self):
        from experiment.config import MAX_SEQ_LEN
        assert MAX_SEQ_LEN == 2048

    def test_time_budget(self):
        from experiment.config import TIME_BUDGET
        assert TIME_BUDGET == 300

    def test_eval_tokens(self):
        from experiment.config import EVAL_TOKENS
        assert EVAL_TOKENS == 40 * 524288

    def test_eval_tokens_exact_value(self):
        from experiment.config import EVAL_TOKENS
        assert EVAL_TOKENS == 20971520


# ---------------------------------------------------------------------------
# GPTConfig defaults
# ---------------------------------------------------------------------------

class TestGPTConfigDefaults:
    """GPTConfig defaults must match the old models.gpt.GPTConfig defaults exactly."""

    def test_default_sequence_len(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.sequence_len == 2048

    def test_default_vocab_size(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.vocab_size == 32768

    def test_default_n_layer(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.n_layer == 12

    def test_default_n_head(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.n_head == 6

    def test_default_n_kv_head(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.n_kv_head == 6

    def test_default_n_embd(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.n_embd == 768

    def test_default_window_pattern(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.window_pattern == "SSSL"

    def test_default_max_steps(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.max_steps == 8

    def test_default_tau_max(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.tau_max == 0.01

    def test_is_dataclass(self):
        from dataclasses import fields
        from experiment.config import GPTConfig
        # Must be a dataclass (has __dataclass_fields__)
        f = fields(GPTConfig)
        names = [fi.name for fi in f]
        assert "sequence_len" in names
        assert "vocab_size" in names
        assert "n_layer" in names
        assert "n_head" in names
        assert "n_kv_head" in names
        assert "n_embd" in names
        assert "window_pattern" in names

    def test_custom_config_overrides_defaults(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig(
            sequence_len=512, vocab_size=1024,
            n_layer=4, n_head=4, n_kv_head=2, n_embd=256,
            window_pattern="SL",
        )
        assert cfg.sequence_len == 512
        assert cfg.vocab_size == 1024
        assert cfg.n_layer == 4
        assert cfg.n_head == 4
        assert cfg.n_kv_head == 2
        assert cfg.n_embd == 256
        assert cfg.window_pattern == "SL"

    def test_field_count_exactly_nine(self):
        """GPTConfig should have exactly 9 fields."""
        from dataclasses import fields
        from experiment.config import GPTConfig
        f = fields(GPTConfig)
        assert len(f) == 9, f"Expected 9 fields, got {len(f)}: {[fi.name for fi in f]}"


# ---------------------------------------------------------------------------
# build_model_config
# ---------------------------------------------------------------------------

class TestBuildModelConfig:
    """build_model_config should compute correct GPTConfig from depth."""

    def test_signature_accepts_explicit_params(self):
        """build_model_config must accept explicit vocab_size, max_steps, tau_max, aspect_ratio, head_dim."""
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

    def test_depth_8_model_dim(self):
        """depth=8, aspect_ratio=64, head_dim=128 -> model_dim=512."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert cfg.n_embd == 512

    def test_depth_8_num_heads(self):
        """depth=8, aspect_ratio=64, head_dim=128 -> num_heads=4."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert cfg.n_head == 4

    def test_depth_8_n_kv_head_equals_n_head(self):
        """n_kv_head should equal n_head (no GQA by default)."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert cfg.n_kv_head == cfg.n_head

    def test_depth_8_n_layer(self):
        """n_layer should always be 1 (single shared block)."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert cfg.n_layer == 1

    def test_depth_8_vocab_size_passthrough(self):
        """vocab_size should be passed through to GPTConfig."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=8, vocab_size=12345)
        assert cfg.vocab_size == 12345

    def test_depth_12_default(self):
        """depth=12 -> model_dim=768, num_heads=6."""
        from experiment.config import build_model_config
        cfg = build_model_config(depth=12, vocab_size=32768)
        assert cfg.n_embd == 768
        assert cfg.n_head == 6

    def test_model_dim_aligned_to_head_dim(self):
        """Model dim should always be aligned to head_dim."""
        from experiment.config import build_model_config
        for depth in [4, 6, 8, 10, 12, 16]:
            cfg = build_model_config(depth=depth, vocab_size=32768, head_dim=128)
            assert cfg.n_embd % 128 == 0

    def test_returns_gptconfig(self):
        """build_model_config should return a GPTConfig instance."""
        from experiment.config import build_model_config, GPTConfig
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert isinstance(cfg, GPTConfig)

    def test_sequence_len_is_max_seq_len(self):
        """sequence_len should default to MAX_SEQ_LEN."""
        from experiment.config import build_model_config, MAX_SEQ_LEN
        cfg = build_model_config(depth=8, vocab_size=32768)
        assert cfg.sequence_len == MAX_SEQ_LEN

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


# ---------------------------------------------------------------------------
# get_tau
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# get_lr_multiplier
# ---------------------------------------------------------------------------

class TestGetLrMultiplier:
    """LR multiplier schedule function must have correct boundary behavior."""

    def test_signature_accepts_explicit_params(self):
        """get_lr_multiplier must accept warmup_ratio, warmdown_ratio, final_lr_frac."""
        from experiment.config import get_lr_multiplier
        import inspect
        sig = inspect.signature(get_lr_multiplier)
        params = list(sig.parameters.keys())
        assert "progress" in params
        assert "warmup_ratio" in params
        assert "warmdown_ratio" in params
        assert "final_lr_frac" in params

    def test_defaults_no_warmup(self):
        """With default warmup_ratio=0.0, progress=0.0 should give 1.0 (no warmup)."""
        from experiment.config import get_lr_multiplier
        assert get_lr_multiplier(0.0) == 1.0

    def test_middle_is_one(self):
        """During the constant phase (between warmup and warmdown), lr_mult should be 1.0."""
        from experiment.config import get_lr_multiplier
        assert get_lr_multiplier(0.3) == 1.0

    def test_boundary_warmdown_start(self):
        """At progress = 1.0 - warmdown_ratio (default 0.5), lr should be 1.0."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(0.5)
        assert val == pytest.approx(1.0, abs=1e-6)

    def test_end_is_final_lr_frac(self):
        """At progress=1.0 with default final_lr_frac=0.0, lr should be ~0.0."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(1.0)
        assert val == pytest.approx(0.0, abs=1e-6)

    def test_warmdown_midpoint(self):
        """At progress=0.75 (midpoint of default warmdown), lr should be ~0.5."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(0.75)
        assert val == pytest.approx(0.5, abs=1e-6)

    def test_with_explicit_warmup(self):
        """With explicit warmup_ratio=0.1, progress=0.0 should give 0.0."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(0.0, warmup_ratio=0.1)
        assert val == pytest.approx(0.0, abs=1e-6)

    def test_with_explicit_warmup_end(self):
        """At warmup_ratio boundary, lr should be 1.0."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(0.1, warmup_ratio=0.1)
        assert val == pytest.approx(1.0, abs=1e-6)

    def test_with_explicit_final_lr_frac(self):
        """At progress=1.0, lr should be final_lr_frac."""
        from experiment.config import get_lr_multiplier
        val = get_lr_multiplier(1.0, final_lr_frac=0.1)
        assert val == pytest.approx(0.1, abs=1e-6)

    def test_monotonic_in_warmdown(self):
        """LR should be monotonically decreasing in warmdown phase."""
        from experiment.config import get_lr_multiplier
        vals = [get_lr_multiplier(p) for p in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]]
        for i in range(len(vals) - 1):
            assert vals[i] >= vals[i + 1], f"Not monotonic: {vals[i]} > {vals[i+1]}"


# ---------------------------------------------------------------------------
# get_muon_momentum
# ---------------------------------------------------------------------------

class TestGetMuonMomentum:
    """Muon momentum schedule must ramp from 0.85 to 0.95 over 300 steps."""

    def test_start(self):
        from experiment.config import get_muon_momentum
        assert get_muon_momentum(0) == pytest.approx(0.85)

    def test_end(self):
        from experiment.config import get_muon_momentum
        assert get_muon_momentum(300) == pytest.approx(0.95)

    def test_clamped_above_300(self):
        from experiment.config import get_muon_momentum
        assert get_muon_momentum(600) == pytest.approx(0.95)
        assert get_muon_momentum(1000) == pytest.approx(0.95)

    def test_midpoint(self):
        from experiment.config import get_muon_momentum
        assert get_muon_momentum(150) == pytest.approx(0.9, abs=1e-6)

    def test_linear_interpolation(self):
        """Momentum should interpolate linearly."""
        from experiment.config import get_muon_momentum
        for step in range(0, 301, 10):
            frac = min(step / 300, 1)
            expected = (1 - frac) * 0.85 + frac * 0.95
            actual = get_muon_momentum(step)
            assert actual == pytest.approx(expected, abs=1e-10), \
                f"Step {step}: expected {expected}, got {actual}"


# ---------------------------------------------------------------------------
# get_weight_decay
# ---------------------------------------------------------------------------

class TestGetWeightDecay:
    """Weight decay schedule must linearly decay from base_wd to 0."""

    def test_signature_accepts_base_wd(self):
        """get_weight_decay must accept progress and base_wd as explicit params."""
        from experiment.config import get_weight_decay
        import inspect
        sig = inspect.signature(get_weight_decay)
        params = list(sig.parameters.keys())
        assert "progress" in params
        assert "base_wd" in params

    def test_start(self):
        from experiment.config import get_weight_decay
        assert get_weight_decay(0.0, base_wd=0.2) == pytest.approx(0.2)

    def test_midpoint(self):
        from experiment.config import get_weight_decay
        assert get_weight_decay(0.5, base_wd=0.2) == pytest.approx(0.1)

    def test_end(self):
        from experiment.config import get_weight_decay
        assert get_weight_decay(1.0, base_wd=0.2) == pytest.approx(0.0)

    def test_different_base_wd(self):
        from experiment.config import get_weight_decay
        assert get_weight_decay(0.0, base_wd=0.5) == pytest.approx(0.5)
        assert get_weight_decay(0.5, base_wd=0.5) == pytest.approx(0.25)
        assert get_weight_decay(1.0, base_wd=0.5) == pytest.approx(0.0)

    def test_base_wd_is_required(self):
        """base_wd must be a required parameter (no default value)."""
        from experiment.config import get_weight_decay
        with pytest.raises(TypeError):
            get_weight_decay(0.5)  # Must fail if base_wd is not provided

    def test_linear_formula(self):
        """Must follow formula: base_wd * (1 - progress)."""
        from experiment.config import get_weight_decay
        for progress in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
            for base_wd in [0.0, 0.1, 0.2, 0.5]:
                expected = base_wd * (1 - progress)
                actual = get_weight_decay(progress, base_wd=base_wd)
                assert actual == pytest.approx(expected, abs=1e-10), \
                    f"progress={progress}, base_wd={base_wd}: expected {expected}, got {actual}"
