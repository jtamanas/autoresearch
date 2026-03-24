"""MLX backend implementation for Apple Silicon."""

import os

import mlx.core as mx
import numpy as np


class MLXBackend:
    """Apple Silicon MLX backend."""

    def __init__(self):
        self.peak_flops = 0.0  # MFU not yet calibrated for MLX

    def get_peak_flops(self) -> float:
        return self.peak_flops

    def get_peak_memory_mb(self) -> float:
        return mx.get_peak_memory() / 1024 / 1024

    def synchronize(self):
        mx.eval()  # Force evaluation of lazy graph

    def seed(self, seed: int):
        mx.random.seed(seed)

    def get_autocast_context(self):
        import contextlib
        return contextlib.nullcontext()

    def get_attention_fn(self):
        return None  # MLX uses mx.fast.scaled_dot_product_attention directly

    def create_dataloader_buffers(self, B, T):
        """MLX doesn't need pre-allocated buffers."""
        return None

    def fill_batch(self, buffers, row_data, B, T):
        """Create mx.array directly from row data."""
        row_array = mx.array(row_data, dtype=mx.int32)
        inputs = row_array[:, :-1]
        targets = row_array[:, 1:]
        return inputs, targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval."""
        from prepare import TOKENIZER_DIR
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return mx.array(np.load(path), dtype=mx.int32)
        # Fallback: load from legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        import torch
        with open(path_pt, "rb") as f:
            arr = torch.load(f, map_location="cpu").numpy()
        return mx.array(arr, dtype=mx.int32)
