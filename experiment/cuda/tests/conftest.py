"""
conftest.py -- Shared fixtures for experiment/cuda test suite.

Post-refactor: imports from experiment.cuda.model, experiment.cuda.optimizer,
and experiment.config instead of the old top-level modules.
"""

import sys
import os
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path so we can import experiment.*
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# New-path imports (the point of this refactor)
# ---------------------------------------------------------------------------

from experiment.cuda.model import (
    GPT, norm, has_ve, apply_rotary_emb,
    CausalSelfAttention, MLP, Block,
    AttnRes, ACTLoop,
)
from experiment.cuda.optimizer import (
    MuonAdamW, adamw_step_fused, muon_step_fused, polar_express_coeffs,
)
from experiment.config import (
    GPTConfig,
    get_lr_multiplier, get_muon_momentum, get_weight_decay, get_tau,
    MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS,
)


def _cpu_attention(q, k, v, causal=True):
    """CPU-compatible attention helper (mirrors the pre-refactor stub)."""
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if k.size(1) < q.size(1):
        repeat_factor = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    y = y.transpose(1, 2).contiguous()
    return y


def _make_train_mod():
    """Build a module-like object that mirrors the train_mod interface for tests."""
    mod = types.ModuleType("train_extracted")
    mod.GPTConfig = GPTConfig
    mod.norm = norm
    mod.has_ve = has_ve
    mod.apply_rotary_emb = apply_rotary_emb
    mod.CausalSelfAttention = CausalSelfAttention
    mod.MLP = MLP
    mod.Block = Block
    mod.GPT = GPT
    mod.AttnRes = AttnRes
    mod.ACTLoop = ACTLoop
    mod.get_tau = get_tau
    mod.polar_express_coeffs = polar_express_coeffs
    mod.MuonAdamW = MuonAdamW
    mod.adamw_step_fused = adamw_step_fused
    mod.muon_step_fused = muon_step_fused
    mod._cpu_attention = _cpu_attention
    mod.get_lr_multiplier = get_lr_multiplier
    mod.get_muon_momentum = get_muon_momentum
    mod.get_weight_decay = get_weight_decay
    return mod


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def train_mod():
    """Provides module with model and optimizer classes (post-refactor, new paths)."""
    return _make_train_mod()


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


@pytest.fixture
def tiny_model(train_mod, tiny_config):
    """A small GPT model on CPU for testing."""
    model = train_mod.GPT(tiny_config)
    model.init_weights()
    model.float()
    return model


@pytest.fixture
def tiny_model_bf16(train_mod, tiny_config):
    """A small GPT model in bfloat16 on CPU for testing."""
    model = train_mod.GPT(tiny_config)
    model.init_weights()
    return model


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


@pytest.fixture
def small_model(train_mod, small_config):
    """A small GPT model on CPU for testing."""
    model = train_mod.GPT(small_config)
    model.init_weights()
    model.float()
    return model


# ---------------------------------------------------------------------------
# Pytest markers
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line("markers", "pre_refactor: tests targeting old monolithic structure")
    config.addinivalue_line("markers", "post_refactor: tests targeting refactored module structure")
    config.addinivalue_line("markers", "gpu: tests requiring CUDA GPU")
