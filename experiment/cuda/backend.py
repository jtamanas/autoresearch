"""CUDA and CPU backend implementations with dataloader/eval support."""

import contextlib
import os
from typing import Optional, Callable

import torch

# H100 BF16 theoretical peak FLOPs
H100_BF16_PEAK_FLOPS = 989.5e12


def _load_flash_attn3():
    """Load Flash Attention 3 kernel, falling back gracefully if unavailable."""
    try:
        from kernels import get_kernel
        cap = torch.cuda.get_device_capability()
        repo = (
            "varunneal/flash-attention-3"
            if cap == (9, 0)
            else "kernels-community/flash-attn3"
        )
        fa3 = get_kernel(repo).flash_attn_interface
        return fa3
    except Exception:
        return None


class CudaBackend:
    """NVIDIA CUDA backend using bfloat16 and Flash Attention 3."""

    def __init__(self):
        self._fa3 = _load_flash_attn3()
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.use_compile = True
        self.peak_flops = H100_BF16_PEAK_FLOPS

    def get_autocast_context(self):
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    def get_attention_fn(self) -> Optional[Callable]:
        if self._fa3 is not None:
            return self._fa3.flash_attn_func
        return None

    def get_peak_flops(self) -> float:
        return self.peak_flops

    def get_peak_memory_mb(self) -> float:
        return torch.cuda.max_memory_allocated() / 1024 / 1024

    def synchronize(self):
        torch.cuda.synchronize()

    def seed(self, seed: int):
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

    def create_dataloader_buffers(self, B, T):
        """Pre-allocate pinned CPU buffer + GPU buffer for async copy."""
        row_buffer = torch.empty((B, T + 1), dtype=torch.long)
        cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=True)
        gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device="cuda")
        return {
            "row_buffer": row_buffer,
            "cpu_buffer": cpu_buffer,
            "gpu_buffer": gpu_buffer,
        }

    def fill_batch(self, buffers, row_data, B, T):
        """Convert row_data (list of B lists of T+1 ints) to GPU tensors via async copy."""
        row_buffer = buffers["row_buffer"]
        for i, row in enumerate(row_data):
            row_buffer[i] = torch.tensor(row, dtype=torch.long)
        cpu_buffer = buffers["cpu_buffer"]
        gpu_buffer = buffers["gpu_buffer"]
        cpu_inputs = cpu_buffer[:B * T].view(B, T)
        cpu_targets = cpu_buffer[B * T:].view(B, T)
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        inputs = gpu_buffer[:B * T].view(B, T)
        targets = gpu_buffer[B * T:].view(B, T)
        return inputs, targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval."""
        from prepare import TOKENIZER_DIR
        import numpy as np
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return torch.from_numpy(np.load(path)).to(device="cuda")
        # Fallback: legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        with open(path_pt, "rb") as f:
            return torch.load(f, map_location="cuda")


class CpuBackend:
    """CPU fallback backend using float32."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.use_compile = False
        self.peak_flops = 0.0

    def get_autocast_context(self):
        return contextlib.nullcontext()

    def get_attention_fn(self) -> Optional[Callable]:
        return None

    def get_peak_flops(self) -> float:
        return 0.0

    def get_peak_memory_mb(self) -> float:
        return 0.0

    def synchronize(self):
        pass

    def seed(self, seed: int):
        torch.manual_seed(seed)

    def create_dataloader_buffers(self, B, T):
        """Pre-allocate CPU buffers (no pinning needed)."""
        row_buffer = torch.empty((B, T + 1), dtype=torch.long)
        cpu_buffer = torch.empty(2 * B * T, dtype=torch.long)
        return {
            "row_buffer": row_buffer,
            "cpu_buffer": cpu_buffer,
            "gpu_buffer": cpu_buffer,  # same buffer on CPU
        }

    def fill_batch(self, buffers, row_data, B, T):
        """Convert row_data (list of B lists of T+1 ints) to CPU tensors."""
        row_buffer = buffers["row_buffer"]
        for i, row in enumerate(row_data):
            row_buffer[i] = torch.tensor(row, dtype=torch.long)
        cpu_buffer = buffers["cpu_buffer"]
        cpu_inputs = cpu_buffer[:B * T].view(B, T)
        cpu_targets = cpu_buffer[B * T:].view(B, T)
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        return cpu_inputs, cpu_targets

    def load_token_bytes(self):
        """Load token byte-length tensor for BPB eval on CPU."""
        from prepare import TOKENIZER_DIR
        import numpy as np
        path = os.path.join(TOKENIZER_DIR, "token_bytes.npy")
        if os.path.exists(path):
            return torch.from_numpy(np.load(path))
        # Fallback: legacy .pt format
        path_pt = os.path.join(TOKENIZER_DIR, "token_bytes.pt")
        with open(path_pt, "rb") as f:
            return torch.load(f, map_location="cpu")
