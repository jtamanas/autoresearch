"""
test_backend.py -- Tests for the new CpuBackend protocol (experiment.cuda.backend).

Tests the backend protocol on CPU since no GPU is required for testing.
Written BEFORE implementation exists to enforce the spec.
"""

import sys
import os
import contextlib

import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Import tests -- these verify the module structure
# ---------------------------------------------------------------------------

class TestBackendImports:
    """Verify CpuBackend and CudaBackend are importable from experiment.cuda.backend."""

    def test_import_cpu_backend(self):
        from experiment.cuda.backend import CpuBackend
        assert CpuBackend is not None

    def test_import_cuda_backend(self):
        from experiment.cuda.backend import CudaBackend
        assert CudaBackend is not None

    def test_cpu_backend_is_class(self):
        from experiment.cuda.backend import CpuBackend
        assert isinstance(CpuBackend, type)

    def test_cuda_backend_is_class(self):
        from experiment.cuda.backend import CudaBackend
        assert isinstance(CudaBackend, type)


# ---------------------------------------------------------------------------
# CpuBackend attribute tests
# ---------------------------------------------------------------------------

class TestCpuBackendAttributes:
    """CpuBackend must expose device, dtype, use_compile, peak_flops as direct attributes."""

    @pytest.fixture
    def backend(self):
        from experiment.cuda.backend import CpuBackend
        return CpuBackend()

    def test_device_is_cpu(self, backend):
        assert backend.device == torch.device("cpu")

    def test_device_type_is_cpu(self, backend):
        assert backend.device.type == "cpu"

    def test_dtype_is_float32(self, backend):
        assert backend.dtype == torch.float32

    def test_use_compile_is_false(self, backend):
        assert backend.use_compile is False

    def test_peak_flops_is_zero(self, backend):
        assert backend.peak_flops == 0.0

    def test_no_config_attribute(self, backend):
        """New backend does NOT have a .config attribute (that was the old API)."""
        # The spec says "no .config attribute, direct .device, .dtype, etc."
        assert not hasattr(backend, "config"), (
            "Backend should not have a .config attribute; use direct attributes instead"
        )
        assert hasattr(backend, "device")
        assert hasattr(backend, "dtype")
        assert hasattr(backend, "use_compile")
        assert hasattr(backend, "peak_flops")


# ---------------------------------------------------------------------------
# CpuBackend method tests
# ---------------------------------------------------------------------------

class TestCpuBackendMethods:
    """CpuBackend must implement the full backend protocol."""

    @pytest.fixture
    def backend(self):
        from experiment.cuda.backend import CpuBackend
        return CpuBackend()

    def test_get_autocast_context_returns_context_manager(self, backend):
        """get_autocast_context should return a context manager (nullcontext-like)."""
        ctx = backend.get_autocast_context()
        # Must be usable as context manager
        with ctx:
            x = torch.randn(2, 2)
            y = x + 1
        assert y.shape == (2, 2)

    def test_get_autocast_context_does_not_change_dtype(self, backend):
        """On CPU, autocast context should not change tensor dtype (nullcontext)."""
        ctx = backend.get_autocast_context()
        with ctx:
            x = torch.randn(2, 2, dtype=torch.float32)
            y = x @ x
        assert y.dtype == torch.float32

    def test_get_attention_fn_returns_none(self, backend):
        """CpuBackend should return None for attention_fn (use default SDPA)."""
        attn_fn = backend.get_attention_fn()
        assert attn_fn is None

    def test_get_peak_flops_returns_zero(self, backend):
        """CPU has no meaningful peak flops."""
        flops = backend.get_peak_flops()
        assert flops == 0.0

    def test_get_peak_memory_mb_returns_zero(self, backend):
        """CPU backend should return 0.0 for peak memory."""
        mem = backend.get_peak_memory_mb()
        assert mem == 0.0

    def test_synchronize_is_noop(self, backend):
        """synchronize should not raise on CPU (it's a noop)."""
        backend.synchronize()  # Must not raise

    def test_seed_does_not_crash(self, backend):
        """seed should accept an integer and not crash."""
        backend.seed(42)  # Must not raise
        backend.seed(0)
        backend.seed(12345)

    def test_seed_sets_torch_manual_seed(self, backend):
        """seed should set the torch manual seed for reproducibility."""
        backend.seed(42)
        a = torch.randn(10)
        backend.seed(42)
        b = torch.randn(10)
        assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# CpuBackend dataloader buffer tests
# ---------------------------------------------------------------------------

class TestCpuBackendBuffers:
    """Test create_dataloader_buffers and fill_batch for the CPU backend."""

    @pytest.fixture
    def backend(self):
        from experiment.cuda.backend import CpuBackend
        return CpuBackend()

    def test_create_dataloader_buffers_returns_dict(self, backend):
        """create_dataloader_buffers should return a dict."""
        buffers = backend.create_dataloader_buffers(B=4, T=64)
        assert isinstance(buffers, dict)

    def test_create_dataloader_buffers_has_required_keys(self, backend):
        """The buffers dict should have row_buffer, cpu_buffer, gpu_buffer keys."""
        buffers = backend.create_dataloader_buffers(B=4, T=64)
        assert "row_buffer" in buffers
        assert "cpu_buffer" in buffers
        assert "gpu_buffer" in buffers

    def test_row_buffer_shape(self, backend):
        """row_buffer should have shape (B, T+1)."""
        B, T = 4, 64
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        assert buffers["row_buffer"].shape == (B, T + 1)

    def test_row_buffer_dtype(self, backend):
        """row_buffer should be long dtype (for token IDs)."""
        buffers = backend.create_dataloader_buffers(B=4, T=64)
        assert buffers["row_buffer"].dtype == torch.long

    def test_cpu_buffer_shape(self, backend):
        """cpu_buffer should have shape (2*B*T,) to hold inputs + targets."""
        B, T = 4, 64
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        assert buffers["cpu_buffer"].shape == (2 * B * T,)

    def test_gpu_buffer_on_cpu_device(self, backend):
        """On CpuBackend, gpu_buffer should still be on CPU."""
        buffers = backend.create_dataloader_buffers(B=4, T=64)
        assert buffers["gpu_buffer"].device.type == "cpu"

    def test_fill_batch_returns_tuple(self, backend):
        """fill_batch should return (inputs, targets) tuple."""
        B, T = 2, 8
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        # row_data is a list of B lists of T+1 ints (per the plan contract)
        row_data = [[b * (T + 1) + t for t in range(T + 1)] for b in range(B)]

        result = backend.fill_batch(buffers, row_data, B, T)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_fill_batch_shapes(self, backend):
        """fill_batch should return tensors of shape (B, T)."""
        B, T = 2, 8
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        # row_data is a list of B lists of T+1 ints
        row_data = [[0] * (T + 1) for _ in range(B)]

        inputs, targets = backend.fill_batch(buffers, row_data, B, T)
        assert inputs.shape == (B, T)
        assert targets.shape == (B, T)

    def test_fill_batch_input_target_offset(self, backend):
        """inputs should be row_data[:][:-1] and targets should be row_data[:][1:]."""
        B, T = 2, 8
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        # row_data is a list of B lists of T+1 ints with known values
        row_data = [[b * 100 + t for t in range(T + 1)] for b in range(B)]

        inputs, targets = backend.fill_batch(buffers, row_data, B, T)
        # Verify against independently constructed expected values from the input lists
        expected_inputs = torch.tensor([row[:-1] for row in row_data], dtype=torch.long)
        expected_targets = torch.tensor([row[1:] for row in row_data], dtype=torch.long)
        assert torch.equal(inputs, expected_inputs), (
            f"inputs mismatch:\n  got:      {inputs}\n  expected: {expected_inputs}"
        )
        assert torch.equal(targets, expected_targets), (
            f"targets mismatch:\n  got:      {targets}\n  expected: {expected_targets}"
        )

    def test_fill_batch_writes_into_preallocated_buffer(self, backend):
        """fill_batch must write into the pre-allocated gpu_buffer, not create new tensors."""
        B, T = 2, 8
        buffers = backend.create_dataloader_buffers(B=B, T=T)
        row_data = [[b * 10 + t for t in range(T + 1)] for b in range(B)]

        inputs, targets = backend.fill_batch(buffers, row_data, B, T)
        gpu_buffer = buffers["gpu_buffer"]
        # The returned tensors should be views into the gpu_buffer's storage
        buf_start = gpu_buffer.data_ptr()
        buf_end = buf_start + gpu_buffer.nelement() * gpu_buffer.element_size()
        assert buf_start <= inputs.data_ptr() < buf_end, (
            "inputs tensor is not a view into the pre-allocated gpu_buffer"
        )
        assert buf_start <= targets.data_ptr() < buf_end, (
            "targets tensor is not a view into the pre-allocated gpu_buffer"
        )


# ---------------------------------------------------------------------------
# CpuBackend load_token_bytes
# ---------------------------------------------------------------------------

class TestCpuBackendLoadTokenBytes:
    """Test load_token_bytes method."""

    @pytest.fixture
    def backend(self):
        from experiment.cuda.backend import CpuBackend
        return CpuBackend()

    def test_load_token_bytes_method_exists(self, backend):
        """CpuBackend should have a load_token_bytes method."""
        assert hasattr(backend, "load_token_bytes")
        assert callable(backend.load_token_bytes)


# ---------------------------------------------------------------------------
# CpuBackend instantiation
# ---------------------------------------------------------------------------

class TestCpuBackendInstantiation:
    """CpuBackend should be instantiable with no arguments."""

    def test_no_args_instantiation(self):
        from experiment.cuda.backend import CpuBackend
        backend = CpuBackend()
        assert backend is not None

    def test_multiple_instances_independent(self):
        from experiment.cuda.backend import CpuBackend
        b1 = CpuBackend()
        b2 = CpuBackend()
        assert b1 is not b2
        assert b1.device == b2.device
