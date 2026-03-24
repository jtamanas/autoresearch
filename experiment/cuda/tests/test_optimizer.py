"""
test_optimizer.py -- Optimizer tests for MuonAdamW.

Same tests as tests/test_optimizer.py but importing from new locations via conftest.
Tests the experiment.cuda.optimizer module.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# MuonAdamW Instantiation Tests
# ---------------------------------------------------------------------------

class TestMuonAdamWInstantiation:
    def test_can_instantiate_with_model(self, train_mod, tiny_model):
        """MuonAdamW should be instantiable via model.setup_optimizer()."""
        optimizer = tiny_model.setup_optimizer()
        assert optimizer is not None
        assert isinstance(optimizer, train_mod.MuonAdamW)

    def test_param_groups_have_kind(self, tiny_model):
        """Every param group should have a 'kind' key ('adamw' or 'muon')."""
        optimizer = tiny_model.setup_optimizer()
        for group in optimizer.param_groups:
            assert 'kind' in group
            assert group['kind'] in ('adamw', 'muon')

    def test_param_groups_have_initial_lr(self, tiny_model):
        """Every param group should have 'initial_lr' after setup."""
        optimizer = tiny_model.setup_optimizer()
        for group in optimizer.param_groups:
            assert 'initial_lr' in group
            assert group['initial_lr'] == group['lr']

    def test_adamw_groups_have_expected_keys(self, tiny_model):
        """AdamW param groups should have betas, eps, weight_decay."""
        optimizer = tiny_model.setup_optimizer()
        for group in optimizer.param_groups:
            if group['kind'] == 'adamw':
                assert 'betas' in group
                assert 'eps' in group
                assert 'weight_decay' in group

    def test_muon_groups_have_expected_keys(self, tiny_model):
        """Muon param groups should have momentum, ns_steps, beta2, weight_decay."""
        optimizer = tiny_model.setup_optimizer()
        for group in optimizer.param_groups:
            if group['kind'] == 'muon':
                assert 'momentum' in group
                assert 'ns_steps' in group
                assert 'beta2' in group
                assert 'weight_decay' in group

    def test_muon_groups_contain_2d_params(self, tiny_model):
        """Muon groups should only contain 2D (matrix) parameters."""
        optimizer = tiny_model.setup_optimizer()
        for group in optimizer.param_groups:
            if group['kind'] == 'muon':
                for p in group['params']:
                    assert p.ndim == 2, f"Muon param has {p.ndim} dims, expected 2"

    def test_adamw_groups_contain_non_matrix_params(self, tiny_model):
        """AdamW groups should contain non-2D params (embeddings, scalars, etc)."""
        optimizer = tiny_model.setup_optimizer()
        adamw_params = []
        for group in optimizer.param_groups:
            if group['kind'] == 'adamw':
                adamw_params.extend(group['params'])
        has_non_2d = any(p.ndim != 2 for p in adamw_params)
        assert has_non_2d, "AdamW should contain at least some non-2D params"

    def test_all_params_accounted_for(self, tiny_model):
        """All model parameters should appear in exactly one param group."""
        optimizer = tiny_model.setup_optimizer()
        opt_params = set()
        for group in optimizer.param_groups:
            for p in group['params']:
                assert id(p) not in opt_params, "Parameter appears in multiple groups"
                opt_params.add(id(p))
        model_params = set(id(p) for p in tiny_model.parameters())
        assert opt_params == model_params, "Not all model params are in optimizer"


# ---------------------------------------------------------------------------
# MuonAdamW Step Tests
# ---------------------------------------------------------------------------

class TestMuonAdamWStep:
    def _make_simple_model_and_optimizer(self, train_mod):
        """Create a simple model with both 2D and non-2D params for testing."""
        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(32, 16)
                self.fc1 = nn.Linear(16, 16, bias=False)
                self.fc2 = nn.Linear(16, 32, bias=False)

            def forward(self, x):
                x = self.emb(x)
                x = F.relu(self.fc1(x))
                return self.fc2(x)

        model = SimpleModel()
        param_groups = [
            dict(kind='adamw', params=[model.emb.weight],
                 lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
            dict(kind='muon', params=[model.fc1.weight],
                 lr=0.01, momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
            dict(kind='muon', params=[model.fc2.weight],
                 lr=0.01, momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
        ]
        optimizer = train_mod.MuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return model, optimizer

    def test_one_step_no_error(self, train_mod):
        """One optimizer step should complete without error."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)
        x = torch.randint(0, 32, (4, 8))
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()
        optimizer.step()  # Should not raise

    def test_step_reduces_loss(self, train_mod):
        """Multiple optimizer steps should reduce loss on a fixed batch."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)
        x = torch.randint(0, 32, (4, 8))
        targets = torch.randint(0, 32, (4, 8))

        losses = []
        for _ in range(10):
            model.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, 32), targets.view(-1))
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    def test_optimizer_state_maintained(self, train_mod):
        """Optimizer state should persist across steps."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)

        x = torch.randint(0, 32, (4, 8))
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()
        optimizer.step()

        adamw_params = [p for g in optimizer.param_groups if g['kind'] == 'adamw' for p in g['params']]
        for p in adamw_params:
            state = optimizer.state[p]
            assert 'step' in state
            assert state['step'] == 1
            assert 'exp_avg' in state
            assert 'exp_avg_sq' in state

        model.zero_grad()
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()
        optimizer.step()

        for p in adamw_params:
            assert optimizer.state[p]['step'] == 2

    def test_muon_state_created(self, train_mod):
        """Muon param groups should create momentum buffers after first step."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)
        x = torch.randint(0, 32, (4, 8))
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()
        optimizer.step()

        for group in optimizer.param_groups:
            if group['kind'] == 'muon':
                p = group['params'][0]
                state = optimizer.state[p]
                assert 'momentum_buffer' in state
                assert 'second_momentum_buffer' in state

    def test_params_change_after_step(self, train_mod):
        """Model parameters should change after an optimizer step."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)
        params_before = {name: p.clone() for name, p in model.named_parameters()}

        x = torch.randint(0, 32, (4, 8))
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()
        optimizer.step()

        any_changed = False
        for name, p in model.named_parameters():
            if not torch.allclose(p, params_before[name]):
                any_changed = True
                break
        assert any_changed, "No parameters changed after optimizer step"

    def test_zero_grad_works(self, train_mod):
        """Gradients should be clearable between steps."""
        model, optimizer = self._make_simple_model_and_optimizer(train_mod)
        x = torch.randint(0, 32, (4, 8))
        loss = F.cross_entropy(model(x).view(-1, 32), torch.randint(0, 32, (32,)))
        loss.backward()

        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad

        model.zero_grad(set_to_none=True)
        all_none = all(p.grad is None for p in model.parameters())
        assert all_none


# ---------------------------------------------------------------------------
# Polar Express Coefficients Tests
# ---------------------------------------------------------------------------

class TestPolarExpressCoeffs:
    def test_coeffs_exist(self, train_mod):
        """polar_express_coeffs should be a list of tuples."""
        coeffs = train_mod.polar_express_coeffs
        assert isinstance(coeffs, list)
        assert len(coeffs) == 5

    def test_coeffs_are_3_tuples(self, train_mod):
        """Each coefficient should be a 3-tuple of floats."""
        for coeff in train_mod.polar_express_coeffs:
            assert len(coeff) == 3
            for val in coeff:
                assert isinstance(val, float)


# ---------------------------------------------------------------------------
# Import path test
# ---------------------------------------------------------------------------

class TestOptimizerImportPath:
    """The optimizer should be importable from experiment.cuda.optimizer."""

    def test_import_muonadamw(self):
        from experiment.cuda.optimizer import MuonAdamW
        assert MuonAdamW is not None

    def test_import_adamw_step_fused(self):
        from experiment.cuda.optimizer import adamw_step_fused
        assert callable(adamw_step_fused)

    def test_import_muon_step_fused(self):
        from experiment.cuda.optimizer import muon_step_fused
        assert callable(muon_step_fused)

    def test_import_polar_express_coeffs(self):
        from experiment.cuda.optimizer import polar_express_coeffs
        assert isinstance(polar_express_coeffs, list)
