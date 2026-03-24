"""Shared config contract: GPTConfig, constants, hyperparameter defaults, schedules."""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Fixed constants (originally in prepare.py)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048
TIME_BUDGET = 300
EVAL_TOKENS = 40 * 524288

# ---------------------------------------------------------------------------
# GPTConfig
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"

# ---------------------------------------------------------------------------
# Hyperparameter defaults
# ---------------------------------------------------------------------------

ASPECT_RATIO = 64
HEAD_DIM = 128
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

# ---------------------------------------------------------------------------
# Shared functions
# ---------------------------------------------------------------------------

def build_model_config(depth, vocab_size, aspect_ratio=ASPECT_RATIO, head_dim=HEAD_DIM, window_pattern="SSSL"):
    """Compute model dimensions from depth and aspect ratio."""
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim
    return GPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=window_pattern,
    )

def get_lr_multiplier(progress, warmup_ratio=WARMUP_RATIO, warmdown_ratio=WARMDOWN_RATIO, final_lr_frac=FINAL_LR_FRAC):
    """LR schedule: warmup -> constant -> warmdown."""
    if progress < warmup_ratio:
        return progress / warmup_ratio if warmup_ratio > 0 else 1.0
    elif progress < 1.0 - warmdown_ratio:
        return 1.0
    else:
        cooldown = (1.0 - progress) / warmdown_ratio
        return cooldown * 1.0 + (1 - cooldown) * final_lr_frac

def get_muon_momentum(step):
    """Momentum ramp: 0.85 -> 0.95 over 300 steps."""
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95

def get_weight_decay(progress, base_wd):
    """Linearly decay weight decay to 0."""
    return base_wd * (1 - progress)
