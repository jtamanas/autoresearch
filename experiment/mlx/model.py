"""MLX GPT model for Apple Silicon."""

import math

import mlx.core as mx
import mlx.nn as nn

from experiment.config import GPTConfig


def norm(x):
    return nn.RMSNorm(x.shape[-1])(x)


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def create_additive_causal_mask(N, dtype=mx.float32):
    """Create an additive causal mask (0 for attend, -inf for masked)."""
    indices = mx.arange(N)
    mask = indices[:, None] < indices[None]
    return mx.where(mask, mx.array(float("-inf"), dtype=dtype), mx.array(0.0, dtype=dtype))


def create_sliding_window_mask(N, window_size, dtype=mx.float32):
    """Create a sliding window causal mask."""
    indices = mx.arange(N)
    causal = indices[:, None] < indices[None]
    window = (indices[:, None] - indices[None]) >= window_size
    mask = mx.where(causal | window, float("-inf"), 0.0)
    return mask.astype(dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)

        self.ve_gate_channels = 32
        self._has_ve = has_ve(layer_idx, config.n_layer)
        if self._has_ve:
            self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)

        self.rope = nn.RoPE(self.head_dim, traditional=False)
        self.scale = math.sqrt(1.0 / self.head_dim)

    def __call__(self, x, ve, mask):
        B, T, C = x.shape
        q = self.c_q(x).reshape(B, T, self.n_head, self.head_dim).transpose(0, 2, 1, 3)
        k = self.c_k(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
        v = self.c_v(x).reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)

        if ve is not None and self._has_ve:
            ve_r = ve.reshape(B, T, self.n_kv_head, self.head_dim).transpose(0, 2, 1, 3)
            gate = 2 * mx.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            gate = gate.transpose(0, 2, 1).reshape(B, self.n_kv_head, T, 1)
            v = v + gate * ve_r

        q = self.rope(q)
        k = self.rope(k)

        # QK norm
        q = q / (mx.sqrt(mx.sum(q * q, axis=-1, keepdims=True)) + 1e-6)
        k = k / (mx.sqrt(mx.sum(k * k, axis=-1, keepdims=True)) + 1e-6)

        if self.n_kv_head < self.n_head:
            n_rep = self.n_head // self.n_kv_head
            k = mx.repeat(k, n_rep, axis=1)
            v = mx.repeat(v, n_rep, axis=1)

        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def __call__(self, x):
        x = self.c_fc(x)
        x = mx.maximum(x, 0) ** 2  # ReLU squared
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.norm1 = nn.RMSNorm(config.n_embd)
        self.norm2 = nn.RMSNorm(config.n_embd)

    def __call__(self, x, ve, mask):
        x = x + self.attn(self.norm1(x), ve, mask)
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [Block(config, i) for i in range(config.n_layer)]
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.final_norm = nn.RMSNorm(config.n_embd)

        self.resid_lambdas = mx.ones((config.n_layer,))
        self.x0_lambdas = mx.zeros((config.n_layer,))

        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = {}
        for i in range(config.n_layer):
            if has_ve(i, config.n_layer):
                self.value_embeds[str(i)] = nn.Embedding(config.vocab_size, kv_dim)

        self._masks = {}

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": long_window, "S": short_window}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = long_window
        return window_sizes

    def _get_mask(self, T, window_size):
        key = (T, window_size)
        if key not in self._masks:
            if window_size >= T:
                self._masks[key] = create_additive_causal_mask(T)
            else:
                self._masks[key] = create_sliding_window_mask(T, window_size)
        return self._masks[key]

    def init_weights(self):
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5

        self.wte.weight = mx.random.normal(shape=self.wte.weight.shape)
        self.lm_head.weight = mx.random.normal(shape=self.lm_head.weight.shape) * 0.001

        for block in self.blocks:
            block.attn.c_q.weight = mx.random.uniform(-s, s, shape=block.attn.c_q.weight.shape)
            block.attn.c_k.weight = mx.random.uniform(-s, s, shape=block.attn.c_k.weight.shape)
            block.attn.c_v.weight = mx.random.uniform(-s, s, shape=block.attn.c_v.weight.shape)
            block.attn.c_proj.weight = mx.zeros_like(block.attn.c_proj.weight)
            block.mlp.c_fc.weight = mx.random.uniform(-s, s, shape=block.mlp.c_fc.weight.shape)
            block.mlp.c_proj.weight = mx.zeros_like(block.mlp.c_proj.weight)

        self.resid_lambdas = mx.ones((self.config.n_layer,))
        self.x0_lambdas = mx.full((self.config.n_layer,), 0.1)

        for ve in self.value_embeds.values():
            ve.weight = mx.random.uniform(-s, s, shape=ve.weight.shape)

        for block in self.blocks:
            if block.attn._has_ve:
                block.attn.ve_gate.weight = mx.zeros_like(block.attn.ve_gate.weight)

    def __call__(self, idx, targets=None, reduction="mean"):
        B, T = idx.shape

        x = self.wte(idx)
        x = nn.RMSNorm(x.shape[-1])(x)
        x0 = x

        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            mask = self._get_mask(T, self.window_sizes[i])
            x = block(x, ve, mask)

        x = self.final_norm(x)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.astype(mx.float32)
        logits = softcap * mx.tanh(logits / softcap)

        if targets is not None:
            logits_flat = logits.reshape(-1, logits.shape[-1])
            targets_flat = targets.reshape(-1)
            if reduction == "mean":
                loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction="mean")
            else:
                loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction="none")
                loss = loss.reshape(B, T)
            return loss
        return logits
