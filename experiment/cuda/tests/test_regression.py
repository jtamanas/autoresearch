"""
Regression tests. Originally compared old (models/) vs new (experiment.cuda/) paths.
After migration verified bit-identical, old paths were deleted. Tests now verify
determinism and correctness of the new paths.
"""

import sys
import os

import pytest
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Shared tiny config values
# ---------------------------------------------------------------------------

TINY_CONFIG_KWARGS = dict(
    sequence_len=64,
    vocab_size=256,
    n_layer=2,
    n_head=2,
    n_kv_head=2,
    n_embd=64,
    window_pattern="SL",
)

SEED = 42

# ---------------------------------------------------------------------------
# Golden values captured after old==new bit-identity was verified
# ---------------------------------------------------------------------------

GOLDEN_PARAM_COUNT = 147524

GOLDEN_NUM_SCALING_PARAMS = {
    "wte": 16384,
    "value_embeds": 16384,
    "lm_head": 16384,
    "transformer_matrices": 98368,
    "scalars": 4,
    "total": 147524,
}

GOLDEN_ESTIMATE_FLOPS = 762240

GOLDEN_WINDOW_SIZES = [(32, 0), (64, 0)]

GOLDEN_PARAM_NAMES = [
    "lm_head.weight",
    "resid_lambdas",
    "transformer.h.0.attn.c_k.weight",
    "transformer.h.0.attn.c_proj.weight",
    "transformer.h.0.attn.c_q.weight",
    "transformer.h.0.attn.c_v.weight",
    "transformer.h.0.mlp.c_fc.weight",
    "transformer.h.0.mlp.c_proj.weight",
    "transformer.h.1.attn.c_k.weight",
    "transformer.h.1.attn.c_proj.weight",
    "transformer.h.1.attn.c_q.weight",
    "transformer.h.1.attn.c_v.weight",
    "transformer.h.1.attn.ve_gate.weight",
    "transformer.h.1.mlp.c_fc.weight",
    "transformer.h.1.mlp.c_proj.weight",
    "transformer.wte.weight",
    "value_embeds.1.weight",
    "x0_lambdas",
]

GOLDEN_PARAM_SHAPES = {
    "resid_lambdas": (2,),
    "x0_lambdas": (2,),
    "transformer.wte.weight": (256, 64),
    "transformer.h.0.attn.c_q.weight": (64, 64),
    "transformer.h.0.attn.c_k.weight": (64, 64),
    "transformer.h.0.attn.c_v.weight": (64, 64),
    "transformer.h.0.attn.c_proj.weight": (64, 64),
    "transformer.h.0.mlp.c_fc.weight": (256, 64),
    "transformer.h.0.mlp.c_proj.weight": (64, 256),
    "transformer.h.1.attn.c_q.weight": (64, 64),
    "transformer.h.1.attn.c_k.weight": (64, 64),
    "transformer.h.1.attn.c_v.weight": (64, 64),
    "transformer.h.1.attn.c_proj.weight": (64, 64),
    "transformer.h.1.attn.ve_gate.weight": (2, 32),
    "transformer.h.1.mlp.c_fc.weight": (256, 64),
    "transformer.h.1.mlp.c_proj.weight": (64, 256),
    "lm_head.weight": (256, 64),
    "value_embeds.1.weight": (256, 64),
}

GOLDEN_LOSS = 5.5479559898376465

GOLDEN_TRAINING_LOSSES = [5.5479559898376465, 5.338985919952393, 5.110230922698975]

GOLDEN_POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

# GPTConfig defaults (from experiment.config.GPTConfig)
GOLDEN_CONFIG_DEFAULTS = dict(
    sequence_len=2048,
    vocab_size=32768,
    n_layer=12,
    n_head=6,
    n_kv_head=6,
    n_embd=768,
    window_pattern="SSSL",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_model():
    """Create model using new import paths."""
    from experiment.cuda.model import GPT
    from experiment.config import GPTConfig
    torch.manual_seed(SEED)
    config = GPTConfig(**TINY_CONFIG_KWARGS)
    model = GPT(config)
    model.init_weights()
    model.float()
    return model, config


def _get_input_data():
    """Get deterministic input data."""
    torch.manual_seed(SEED + 1000)
    B, T = 2, 16
    vocab_size = TINY_CONFIG_KWARGS["vocab_size"]
    idx = torch.randint(0, vocab_size, (B, T))
    targets = torch.randint(0, vocab_size, (B, T))
    return idx, targets


# ---------------------------------------------------------------------------
# GPTConfig regression
# ---------------------------------------------------------------------------

class TestGPTConfigRegression:
    """GPTConfig from experiment.config must have the known correct defaults."""

    def test_defaults(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig()
        assert cfg.sequence_len == GOLDEN_CONFIG_DEFAULTS["sequence_len"]
        assert cfg.vocab_size == GOLDEN_CONFIG_DEFAULTS["vocab_size"]
        assert cfg.n_layer == GOLDEN_CONFIG_DEFAULTS["n_layer"]
        assert cfg.n_head == GOLDEN_CONFIG_DEFAULTS["n_head"]
        assert cfg.n_kv_head == GOLDEN_CONFIG_DEFAULTS["n_kv_head"]
        assert cfg.n_embd == GOLDEN_CONFIG_DEFAULTS["n_embd"]
        assert cfg.window_pattern == GOLDEN_CONFIG_DEFAULTS["window_pattern"]

    def test_custom_values(self):
        from experiment.config import GPTConfig
        cfg = GPTConfig(**TINY_CONFIG_KWARGS)
        assert cfg.sequence_len == TINY_CONFIG_KWARGS["sequence_len"]
        assert cfg.vocab_size == TINY_CONFIG_KWARGS["vocab_size"]
        assert cfg.n_layer == TINY_CONFIG_KWARGS["n_layer"]
        assert cfg.n_head == TINY_CONFIG_KWARGS["n_head"]
        assert cfg.n_kv_head == TINY_CONFIG_KWARGS["n_kv_head"]
        assert cfg.n_embd == TINY_CONFIG_KWARGS["n_embd"]
        assert cfg.window_pattern == TINY_CONFIG_KWARGS["window_pattern"]


# ---------------------------------------------------------------------------
# Model structure regression
# ---------------------------------------------------------------------------

class TestModelStructureRegression:
    """New GPT model must have the known correct structure."""

    def test_parameter_names(self):
        model, _ = _make_model()
        names = sorted([n for n, _ in model.named_parameters()])
        assert names == GOLDEN_PARAM_NAMES

    def test_parameter_shapes(self):
        model, _ = _make_model()
        shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
        assert shapes == GOLDEN_PARAM_SHAPES

    def test_parameter_count(self):
        model, _ = _make_model()
        count = sum(p.numel() for p in model.parameters())
        assert count == GOLDEN_PARAM_COUNT

    def test_num_scaling_params(self):
        model, _ = _make_model()
        assert model.num_scaling_params() == GOLDEN_NUM_SCALING_PARAMS

    def test_estimate_flops(self):
        model, _ = _make_model()
        assert model.estimate_flops() == GOLDEN_ESTIMATE_FLOPS

    def test_window_sizes(self):
        model, _ = _make_model()
        assert model.window_sizes == GOLDEN_WINDOW_SIZES


# ---------------------------------------------------------------------------
# Weight initialization regression
# ---------------------------------------------------------------------------

class TestWeightInitRegression:
    """init_weights must be deterministic given the same seed."""

    def test_init_is_deterministic(self):
        """Two models initialised with the same seed must be bit-identical."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()

        for (name_a, p_a), (name_b, p_b) in zip(
            sorted(model_a.named_parameters()),
            sorted(model_b.named_parameters()),
        ):
            assert name_a == name_b
            assert torch.equal(p_a.data, p_b.data), (
                f"Parameter {name_a} differs between two identically-seeded inits.\n"
                f"Max diff: {(p_a.data - p_b.data).abs().max().item()}"
            )

    def test_buffers_deterministic(self):
        """Registered buffers (cos, sin) must be identical across two inits."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()

        bufs_a = dict(model_a.named_buffers())
        bufs_b = dict(model_b.named_buffers())
        assert set(bufs_a.keys()) == set(bufs_b.keys())
        assert set(bufs_a.keys()) == {"cos", "sin"}
        for name in bufs_a:
            assert torch.equal(bufs_a[name], bufs_b[name]), (
                f"Buffer {name} differs between two identically-seeded inits."
            )


# ---------------------------------------------------------------------------
# Forward pass regression
# ---------------------------------------------------------------------------

class TestForwardPassRegression:
    """Forward pass must be deterministic and match the golden loss value."""

    def test_loss_matches_golden(self):
        """Forward pass loss must equal the pre-captured golden value."""
        model, _ = _make_model()
        idx, targets = _get_input_data()
        loss = model(idx, targets)
        assert loss.item() == GOLDEN_LOSS, (
            f"Loss {loss.item()} does not match golden value {GOLDEN_LOSS}"
        )

    def test_forward_is_deterministic(self):
        """Two forward passes with identically-seeded models must give equal loss."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        idx, targets = _get_input_data()

        loss_a = model_a(idx, targets)
        loss_b = model_b(idx, targets)
        assert torch.equal(loss_a, loss_b), (
            f"Forward pass not deterministic: {loss_a.item()} vs {loss_b.item()}"
        )

    def test_logits_deterministic(self):
        """Logits from two identically-seeded models must be bit-identical."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        idx, _ = _get_input_data()

        logits_a = model_a(idx)
        logits_b = model_b(idx)
        assert torch.equal(logits_a, logits_b), (
            f"Logits not deterministic.\n"
            f"Max diff: {(logits_a - logits_b).abs().max().item()}"
        )

    def test_loss_reduction_none_deterministic(self):
        """Per-token losses must be deterministic across identically-seeded runs."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        idx, targets = _get_input_data()

        loss_a = model_a(idx, targets, reduction="none")
        loss_b = model_b(idx, targets, reduction="none")
        assert torch.equal(loss_a, loss_b), (
            f"Per-token losses not deterministic.\n"
            f"Max diff: {(loss_a - loss_b).abs().max().item()}"
        )


# ---------------------------------------------------------------------------
# Optimizer regression
# ---------------------------------------------------------------------------

class TestOptimizerRegression:
    """Optimizer setup must produce the known-correct param group structure."""

    def test_optimizer_is_muon_adamw(self):
        """setup_optimizer should return a MuonAdamW instance."""
        from experiment.cuda.optimizer import MuonAdamW
        model, _ = _make_model()
        opt = model.setup_optimizer()
        assert isinstance(opt, MuonAdamW)

    def test_optimizer_param_group_count(self):
        """setup_optimizer should return exactly 9 param groups for the tiny config."""
        model, _ = _make_model()
        opt = model.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        assert len(opt.param_groups) == 9

    def test_optimizer_param_groups_have_kind_and_lr(self):
        """Every param group must have a 'kind' and matching 'lr'/'initial_lr'."""
        model, _ = _make_model()
        opt = model.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        for g in opt.param_groups:
            assert "kind" in g
            assert g["kind"] in ("adamw", "muon")
            assert "lr" in g
            assert "initial_lr" in g
            assert len(g["params"]) >= 1

    def test_optimizer_deterministic_param_groups(self):
        """Two calls to setup_optimizer on identically-seeded models give same structure."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        opt_a = model_a.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        opt_b = model_b.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        assert len(opt_a.param_groups) == len(opt_b.param_groups)
        for g_a, g_b in zip(opt_a.param_groups, opt_b.param_groups):
            assert g_a["kind"] == g_b["kind"]
            assert g_a["lr"] == g_b["lr"]
            assert g_a["initial_lr"] == g_b["initial_lr"]
            assert len(g_a["params"]) == len(g_b["params"])


# ---------------------------------------------------------------------------
# Training step regression
# ---------------------------------------------------------------------------

class TestTrainingStepRegression:
    """Multiple training steps must be deterministic."""

    def _run_training_steps(self, model, n_steps=3):
        """Run n_steps of training on fixed data and return final params + losses."""
        optimizer = model.setup_optimizer(
            embedding_lr=0.01, unembedding_lr=0.001,
            matrix_lr=0.01, scalar_lr=0.01, weight_decay=0.0,
        )
        losses = []
        for step in range(n_steps):
            idx, targets = _get_input_data()  # same data every step (deterministic)
            model.zero_grad(set_to_none=True)
            loss = model(idx, targets)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        final_params = {n: p.data.clone() for n, p in sorted(model.named_parameters())}
        return losses, final_params

    def test_3_step_losses_match_golden(self):
        """Losses over 3 training steps must match the golden values."""
        model, _ = _make_model()
        losses, _ = self._run_training_steps(model, n_steps=3)
        for i, (actual, expected) in enumerate(zip(losses, GOLDEN_TRAINING_LOSSES)):
            assert actual == expected, (
                f"Step {i} loss {actual} does not match golden value {expected}"
            )

    def test_3_step_losses_deterministic(self):
        """Two identically-seeded runs must produce identical losses."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        losses_a, _ = self._run_training_steps(model_a, n_steps=3)
        losses_b, _ = self._run_training_steps(model_b, n_steps=3)
        for i, (la, lb) in enumerate(zip(losses_a, losses_b)):
            assert la == lb, f"Step {i} loss mismatch: {la} vs {lb}"

    def test_3_step_params_deterministic(self):
        """After 3 training steps, parameters must be identical across two seeded runs."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        _, params_a = self._run_training_steps(model_a, n_steps=3)
        _, params_b = self._run_training_steps(model_b, n_steps=3)
        assert set(params_a.keys()) == set(params_b.keys())
        for name in sorted(params_a.keys()):
            assert torch.equal(params_a[name], params_b[name]), (
                f"Parameter {name} not identical after 3 steps.\n"
                f"Max diff: {(params_a[name] - params_b[name]).abs().max().item()}"
            )

    def test_gradients_deterministic_after_backward(self):
        """After a single backward pass, gradients must be identical across two seeded runs."""
        model_a, _ = _make_model()
        model_b, _ = _make_model()
        idx, targets = _get_input_data()

        loss_a = model_a(idx, targets)
        loss_a.backward()

        loss_b = model_b(idx, targets)
        loss_b.backward()

        for (name_a, p_a), (name_b, p_b) in zip(
            sorted(model_a.named_parameters()),
            sorted(model_b.named_parameters()),
        ):
            assert name_a == name_b
            if p_a.grad is not None:
                assert p_b.grad is not None, f"Gradient missing for {name_b} in second run"
                assert torch.equal(p_a.grad, p_b.grad), (
                    f"Gradient for {name_a} not identical across runs.\n"
                    f"Max diff: {(p_a.grad - p_b.grad).abs().max().item()}"
                )
            else:
                assert p_b.grad is None, f"Unexpected gradient for {name_b} in second run"


# ---------------------------------------------------------------------------
# Polar express coefficients regression
# ---------------------------------------------------------------------------

class TestPolarExpressCoeffsRegression:
    """polar_express_coeffs must match the golden values."""

    def test_coeffs_match_golden(self):
        from experiment.cuda.optimizer import polar_express_coeffs
        assert polar_express_coeffs == GOLDEN_POLAR_COEFFS

    def test_coeffs_count(self):
        from experiment.cuda.optimizer import polar_express_coeffs
        assert len(polar_express_coeffs) == 5

    def test_coeffs_are_3_tuples(self):
        from experiment.cuda.optimizer import polar_express_coeffs
        for coeff in polar_express_coeffs:
            assert len(coeff) == 3
            for val in coeff:
                assert isinstance(val, float)


# ---------------------------------------------------------------------------
# Schedule function regression
# ---------------------------------------------------------------------------

class TestScheduleRegression:
    """Schedule functions must match the known-correct formulas."""

    def test_lr_multiplier_matches_formula(self):
        """get_lr_multiplier with default params should match the reference formula."""
        from experiment.config import get_lr_multiplier

        WARMUP_RATIO = 0.0
        WARMDOWN_RATIO = 0.5
        FINAL_LR_FRAC = 0.0

        def reference(progress):
            if progress < WARMUP_RATIO:
                return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
            elif progress < 1.0 - WARMDOWN_RATIO:
                return 1.0
            else:
                cooldown = (1.0 - progress) / WARMDOWN_RATIO
                return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

        for progress in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            assert get_lr_multiplier(progress) == reference(progress), (
                f"LR multiplier mismatch at progress={progress}"
            )

    def test_muon_momentum_matches_formula(self):
        """get_muon_momentum should match the reference formula."""
        from experiment.config import get_muon_momentum

        def reference(step):
            frac = min(step / 300, 1)
            return (1 - frac) * 0.85 + frac * 0.95

        for step in [0, 1, 10, 50, 100, 150, 200, 299, 300, 500, 1000]:
            assert get_muon_momentum(step) == reference(step), (
                f"Muon momentum mismatch at step={step}"
            )

    def test_weight_decay_matches_formula(self):
        """get_weight_decay(progress, base_wd=0.2) should match the reference formula."""
        from experiment.config import get_weight_decay

        WEIGHT_DECAY = 0.2

        def reference(progress):
            return WEIGHT_DECAY * (1 - progress)

        for progress in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
            assert get_weight_decay(progress, base_wd=0.2) == reference(progress), (
                f"Weight decay mismatch at progress={progress}"
            )


# ---------------------------------------------------------------------------
# Model imports GPTConfig from experiment.config (not local)
# ---------------------------------------------------------------------------

class TestModelUsesSharedConfig:
    """experiment.cuda.model.GPT must use GPTConfig from experiment.config, not define its own."""

    def test_gptconfig_is_same_class(self):
        """The GPTConfig used by experiment.cuda.model should be the one from experiment.config."""
        from experiment.config import GPTConfig as SharedConfig
        from experiment.cuda.model import GPT

        cfg = SharedConfig(**TINY_CONFIG_KWARGS)
        model = GPT(cfg)
        assert model is not None
        assert model.config.sequence_len == TINY_CONFIG_KWARGS["sequence_len"]

    def test_model_module_imports_config_from_experiment(self):
        """The model module should import GPTConfig from experiment.config."""
        import experiment.cuda.model as model_module
        from experiment.config import GPTConfig as SharedConfig
        if hasattr(model_module, "GPTConfig"):
            assert model_module.GPTConfig is SharedConfig, (
                "experiment.cuda.model.GPTConfig should be the same object as "
                "experiment.config.GPTConfig (imported, not redefined)"
            )


# ---------------------------------------------------------------------------
# Utility function regression
# ---------------------------------------------------------------------------

class TestUtilityFunctionRegression:
    """Utility functions (norm, has_ve, apply_rotary_emb) must exist and work correctly."""

    def test_norm_exists_and_deterministic(self):
        from experiment.cuda.model import norm
        torch.manual_seed(SEED)
        x = torch.randn(2, 4, 64)
        out_a = norm(x)
        out_b = norm(x)
        assert torch.equal(out_a, out_b)
        assert out_a.shape == x.shape

    def test_has_ve_known_values(self):
        from experiment.cuda.model import has_ve
        # Golden values: even-indexed layers (0-based from last) get value embeds
        assert has_ve(0, 2) is False
        assert has_ve(1, 2) is True
        assert has_ve(0, 3) is True
        assert has_ve(1, 3) is False
        assert has_ve(2, 3) is True

    def test_apply_rotary_emb_exists_and_deterministic(self):
        from experiment.cuda.model import apply_rotary_emb
        torch.manual_seed(SEED)
        x = torch.randn(2, 8, 4, 16)
        cos = torch.randn(1, 8, 1, 8)
        sin = torch.randn(1, 8, 1, 8)
        out_a = apply_rotary_emb(x, cos, sin)
        out_b = apply_rotary_emb(x, cos, sin)
        assert torch.equal(out_a, out_b)
        assert out_a.shape == x.shape
