"""GPT model definition: GPTConfig, CausalSelfAttention, MLP, Block, GPT."""

from dataclasses import dataclass
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.config import GPTConfig


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx, n_layer):
    """Returns True if layer should have Value Embedding (alternating, last always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx, attn_fn: Optional[Callable] = None):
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
        self.ve_gate = (
            nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, config.n_layer)
            else None
        )
        # attn_fn: FA3 flash_attn_func (CUDA) or None -> falls back to SDPA
        self.attn_fn = attn_fn

    def forward(self, x, ve, cos_sin, window_size):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Value residual (ResFormer): mix in value embedding with input-dependent gate per head
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)

        if self.attn_fn is not None:
            # Flash Attention 3 path: expects (B, T, H, D) layout, causal + sliding window
            y = self.attn_fn(q, k, v, causal=True, window_size=window_size)
        else:
            # Standard scaled dot-product attention path (CPU / non-FA3 CUDA)
            # SDPA expects (B, H, T, D) — transpose from (B, T, H, D)
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
            # Repeat k/v heads if using GQA
            if self.n_kv_head < self.n_head:
                repeat = self.n_head // self.n_kv_head
                k_t = k_t.repeat_interleave(repeat, dim=1)
                v_t = v_t.repeat_interleave(repeat, dim=1)
            y = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            y = y.transpose(1, 2)

        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config, layer_idx, attn_fn: Optional[Callable] = None):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx, attn_fn=attn_fn)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)
        x = x + self.mlp(norm(x))
        return x


class AttnRes(nn.Module):
    """Selective depth-wise attention over computational history."""

    def __init__(self, config):
        super().__init__()
        self.W_q = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, h_prev, state_history):
        q = self.W_q(h_prev)                           # [B, T, D]
        keys = torch.stack(state_history)               # [K, B, T, D]
        normed_keys = F.rms_norm(keys, (keys.size(-1),))
        scores = (q * normed_keys).sum(dim=-1)          # [K, B, T]
        alpha = F.softmax(scores, dim=0)                # [K, B, T]
        x_k = (alpha.unsqueeze(-1) * keys).sum(dim=0)   # [B, T, D]
        return x_k


class ACTLoop(nn.Module):
    """Adaptive Computation Time loop with AttnRes and shared Block."""

    def __init__(self, config, attn_fn=None):
        super().__init__()
        self.max_steps = config.max_steps
        self.attn_res = AttnRes(config)
        self.block = Block(config, layer_idx=0, attn_fn=attn_fn)
        self.W_halt = nn.Linear(config.n_embd, 1, bias=True)

    def forward(self, h_0, idx, cos_sin, window_size):
        B, T, D = h_0.shape
        cumulative_halt = torch.zeros(B, T, 1, device=h_0.device, dtype=h_0.dtype)
        ponder_cost = torch.zeros(B, T, 1, device=h_0.device, dtype=h_0.dtype)
        H_final = torch.zeros_like(h_0)
        state_history = [h_0]

        for k in range(1, self.max_steps + 1):
            x_k = self.attn_res(state_history[-1], state_history)
            h_k = self.block(x_k, ve=None, cos_sin=cos_sin, window_size=window_size)
            state_history.append(h_k)

            raw_p_k = torch.sigmoid(self.W_halt(h_k))  # [B, T, 1]

            if k == self.max_steps:
                p_k = 1.0 - cumulative_halt
            else:
                p_k = torch.minimum(raw_p_k, 1.0 - cumulative_halt)

            cumulative_halt = cumulative_halt + p_k
            ponder_cost = ponder_cost + p_k * k
            H_final = H_final + p_k * h_k

            if not self.training and (cumulative_halt >= 1.0).all():
                break

        expected_steps = ponder_cost.mean()
        ponder_cost_scalar = ponder_cost.mean()
        return H_final, ponder_cost_scalar, expected_steps


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, attn_fn: Optional[Callable] = None):
        super().__init__()
        self.config = config
        self.attn_fn = attn_fn
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.act_loop = ACTLoop(config, attn_fn=attn_fn)
        # Rotary embeddings
        head_dim = config.n_embd // config.n_head
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Block weights (single shared block inside ACTLoop)
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5
        block = self.act_loop.block
        torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
        torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
        torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
        torch.nn.init.zeros_(block.attn.c_proj.weight)
        torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
        torch.nn.init.zeros_(block.mlp.c_proj.weight)
        # VE gate (exists due to has_ve but never used — init to zero)
        if block.attn.ve_gate is not None:
            torch.nn.init.zeros_(block.attn.ve_gate.weight)
        # AttnRes: W_q zero-init (Kimi approach)
        torch.nn.init.zeros_(self.act_loop.attn_res.W_q.weight)
        # W_halt: weight zero, bias -3.0
        torch.nn.init.zeros_(self.act_loop.W_halt.weight)
        torch.nn.init.constant_(self.act_loop.W_halt.bias, -3.0)
        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        # Cast embeddings to bf16
        self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        if device is None:
            device = self.transformer.wte.weight.device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def estimate_flops(self):
        """Estimated FLOPs per token (forward + backward)."""
        block_params = sum(p.numel() for p in self.act_loop.block.parameters())
        attn_res_params = sum(p.numel() for p in self.act_loop.attn_res.parameters())
        h = self.config.n_head
        q = self.config.n_embd // self.config.n_head
        t = self.config.sequence_len
        per_step = 6 * (block_params + attn_res_params) + 12 * h * q * t
        return per_step * self.config.max_steps

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        act_loop_params = sum(p.numel() for p in self.act_loop.parameters())
        total = wte + lm_head + act_loop_params
        return {
            "wte": wte,
            "lm_head": lm_head,
            "act_loop": act_loop_params,
            "total": total,
        }

    def setup_optimizer(
        self,
        unembedding_lr=0.004,
        embedding_lr=0.2,
        matrix_lr=0.02,
        weight_decay=0.0,
        adam_betas=(0.8, 0.95),
        scalar_lr=0.5,
    ):
        from experiment.cuda.optimizer import MuonAdamW

        model_dim = self.config.n_embd
        matrix_params = list(self.act_loop.block.parameters()) + list(self.act_loop.attn_res.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        halt_params = list(self.act_loop.W_halt.parameters())

        assert len(list(self.parameters())) == (
            len(matrix_params)
            + len(embedding_params)
            + len(lm_head_params)
            + len(halt_params)
        )
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print(f"Scaling AdamW LRs by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind="adamw", params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=embedding_params, lr=embedding_lr * dmodel_lr_scale,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=halt_params, lr=scalar_lr,
                 betas=adam_betas, eps=1e-10, weight_decay=0.0),
        ]
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(
                kind="muon", params=group_params, lr=matrix_lr,
                momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=weight_decay,
            ))
        optimizer = MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward(self, idx, targets=None, reduction="mean", progress=0.0):
        B, T = idx.size()
        assert T <= self.cos.size(1)
        cos_sin = self.cos[:, :T], self.sin[:, :T]

        x = self.transformer.wte(idx)
        h_0 = norm(x)
        window_size = (self.config.sequence_len, 0)

        H_final, ponder_cost, expected_steps = self.act_loop(h_0, idx, cos_sin, window_size)
        self.act_loop._expected_steps = expected_steps.detach()

        x = norm(H_final)

        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            task_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=reduction,
            )
            from experiment.config import get_tau
            tau = get_tau(progress, self.config.tau_max)
            total_loss = task_loss + tau * ponder_cost
            return total_loss
        return logits
