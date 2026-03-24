"""
tests/test_prepare.py — Data pipeline tests for prepare.py.

Tests constants, tokenizer wrapper, and dataloader behavior.
Many tests are skipped if the data/tokenizer cache does not exist
(since downloading data is expensive and not suitable for CI).
"""

import os
import sys
import math
import pytest
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# We can import constants from prepare.py safely (no CUDA code at module level)
# but some functions require data files. We guard those.
try:
    from prepare import (
        MAX_SEQ_LEN, TIME_BUDGET, EVAL_TOKENS, VOCAB_SIZE,
        CACHE_DIR, DATA_DIR, TOKENIZER_DIR,
        SPECIAL_TOKENS, BOS_TOKEN, SPLIT_PATTERN,
    )
    PREPARE_IMPORTABLE = True
except ImportError as e:
    PREPARE_IMPORTABLE = False
    IMPORT_ERROR = str(e)

try:
    from experiment.cuda.backend import CpuBackend
    HAS_BACKEND = True
except ImportError:
    HAS_BACKEND = False

TOKENIZER_EXISTS = PREPARE_IMPORTABLE and os.path.exists(
    os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
)
DATA_EXISTS = PREPARE_IMPORTABLE and os.path.isdir(DATA_DIR) and any(
    f.endswith(".parquet") for f in os.listdir(DATA_DIR)
) if PREPARE_IMPORTABLE and os.path.isdir(DATA_DIR) else False


# ---------------------------------------------------------------------------
# Constants Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not PREPARE_IMPORTABLE, reason="prepare.py not importable")
class TestConstants:
    def test_max_seq_len(self):
        assert MAX_SEQ_LEN == 2048

    def test_time_budget(self):
        assert TIME_BUDGET == 300

    def test_eval_tokens(self):
        assert EVAL_TOKENS == 40 * 524288

    def test_vocab_size(self):
        assert VOCAB_SIZE == 8192

    def test_special_tokens_count(self):
        assert len(SPECIAL_TOKENS) == 4

    def test_bos_token_is_special(self):
        assert BOS_TOKEN in SPECIAL_TOKENS

    def test_cache_dir_set(self):
        assert CACHE_DIR is not None
        assert "autoresearch" in CACHE_DIR

    def test_split_pattern_is_string(self):
        assert isinstance(SPLIT_PATTERN, str)
        assert len(SPLIT_PATTERN) > 0


# ---------------------------------------------------------------------------
# Tokenizer Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not TOKENIZER_EXISTS, reason="Tokenizer not trained (run prepare.py first)")
class TestTokenizer:
    @pytest.fixture
    def tokenizer(self):
        from prepare import Tokenizer
        return Tokenizer.from_directory()

    def test_load_from_directory(self, tokenizer):
        """Tokenizer should load from cache directory."""
        assert tokenizer is not None

    def test_vocab_size(self, tokenizer):
        """Vocab size should match expected size."""
        vocab_size = tokenizer.get_vocab_size()
        assert vocab_size > 0
        # Should be close to VOCAB_SIZE + special tokens
        assert vocab_size <= VOCAB_SIZE + len(SPECIAL_TOKENS) + 300  # some slack for BPE

    def test_bos_token_id(self, tokenizer):
        """BOS token ID should be a valid non-negative integer."""
        bos_id = tokenizer.get_bos_token_id()
        assert isinstance(bos_id, int)
        assert bos_id >= 0
        assert bos_id < tokenizer.get_vocab_size()

    def test_encode_string(self, tokenizer):
        """Encoding a string should return a list of ints."""
        text = "Hello, world!"
        ids = tokenizer.encode(text)
        assert isinstance(ids, list)
        assert len(ids) > 0
        assert all(isinstance(i, int) for i in ids)

    def test_encode_with_prepend(self, tokenizer):
        """Encoding with prepend should add BOS at start."""
        text = "Hello"
        ids_no_bos = tokenizer.encode(text)
        ids_with_bos = tokenizer.encode(text, prepend=BOS_TOKEN)
        assert len(ids_with_bos) == len(ids_no_bos) + 1
        assert ids_with_bos[0] == tokenizer.get_bos_token_id()

    def test_encode_batch(self, tokenizer):
        """Encoding a batch should return a list of lists."""
        texts = ["Hello", "World", "Test"]
        ids = tokenizer.encode(texts)
        assert isinstance(ids, list)
        assert len(ids) == 3
        assert all(isinstance(row, list) for row in ids)

    def test_decode_roundtrip(self, tokenizer):
        """Encoding then decoding should recover the original text."""
        text = "Hello world! Numbers: 123."
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        assert decoded == text

    def test_encode_empty_string(self, tokenizer):
        """Encoding empty string should return empty list."""
        ids = tokenizer.encode("")
        assert ids == []

    def test_encode_unicode(self, tokenizer):
        """Tokenizer should handle unicode text."""
        text = "Unicode test: cafe\u0301"
        ids = tokenizer.encode(text)
        assert len(ids) > 0
        decoded = tokenizer.decode(ids)
        assert decoded == text


# ---------------------------------------------------------------------------
# DataLoader Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (TOKENIZER_EXISTS and DATA_EXISTS),
    reason="Data and/or tokenizer not available (run prepare.py first)"
)
class TestDataLoader:
    """Tests for make_dataloader. Requires data and tokenizer to be prepared."""

    @pytest.fixture
    def tokenizer(self):
        from prepare import Tokenizer
        return Tokenizer.from_directory()

    @pytest.fixture
    def backend(self):
        from experiment.cuda.backend import CpuBackend
        return CpuBackend()

    def test_make_dataloader_returns_generator(self, tokenizer, backend):
        """make_dataloader should return a generator."""
        from prepare import make_dataloader
        loader = make_dataloader(tokenizer, 2, 64, "val", backend)
        assert hasattr(loader, '__next__')

    def test_dataloader_batch_shapes(self, tokenizer, backend):
        """Dataloader should yield (inputs, targets, epoch) with correct shapes."""
        from prepare import make_dataloader
        B, T = 2, 64
        loader = make_dataloader(tokenizer, B, T, "val", backend)
        inputs, targets, epoch = next(loader)
        assert inputs.shape == (B, T)
        assert targets.shape == (B, T)
        assert isinstance(epoch, int)


# ---------------------------------------------------------------------------
# Token Bytes Tests
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not TOKENIZER_EXISTS, reason="Tokenizer not trained")
class TestTokenBytes:
    def test_get_token_bytes(self):
        """get_token_bytes should return a numpy array of byte lengths."""
        from prepare import get_token_bytes
        import numpy as np
        tb = get_token_bytes()
        assert isinstance(tb, np.ndarray)
        assert tb.dtype == np.int32
        assert tb.min() >= 0  # byte lengths are non-negative

    def test_special_tokens_have_zero_bytes(self):
        """Special tokens should have 0 byte length."""
        from prepare import get_token_bytes, Tokenizer
        tb = get_token_bytes()
        tokenizer = Tokenizer.from_directory()
        bos_id = tokenizer.get_bos_token_id()
        assert tb[bos_id] == 0


# ---------------------------------------------------------------------------
# Evaluate BPB Tests
# ---------------------------------------------------------------------------

class TestEvaluateBPB:
    @pytest.mark.skipif(
        not (TOKENIZER_EXISTS and DATA_EXISTS),
        reason="Data and/or tokenizer not available"
    )
    def test_evaluate_bpb_signature(self):
        """evaluate_bpb should accept (model, tokenizer, batch_size, backend)."""
        from prepare import evaluate_bpb
        import inspect
        sig = inspect.signature(evaluate_bpb)
        params = list(sig.parameters.keys())
        assert 'model' in params
        assert 'tokenizer' in params
        assert 'batch_size' in params
        assert 'backend' in params
