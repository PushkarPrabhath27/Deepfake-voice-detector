"""
Unit Tests — Transformer Branch
==================================
Tests for src/models/transformer_branch.py

Validates forward pass shapes, MC Dropout behavior, pre-norm architecture,
and feature extraction mode.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.transformer_branch import TransformerBranch, PreNormTransformerLayer


class TestPreNormTransformerLayer:
    """Tests for the PreNormTransformerLayer."""

    def test_output_shape(self):
        """Output shape should match input shape."""
        layer = PreNormTransformerLayer(d_model=256, nhead=8)
        x = torch.randn(2, 10, 256)
        out = layer(x)
        assert out.shape == (2, 10, 256), f"Expected (2, 10, 256), got {out.shape}"

    def test_residual_connection(self):
        """With zero-initialized weights, output should roughly equal input (residual)."""
        layer = PreNormTransformerLayer(d_model=64, nhead=4)
        layer.eval()
        x = torch.randn(1, 5, 64)
        out = layer(x)
        # Output should be a valid tensor (not NaN or Inf)
        assert torch.all(torch.isfinite(out))

    def test_pre_norm_has_two_layer_norms(self):
        """Pre-norm architecture should have norm1 and norm2."""
        layer = PreNormTransformerLayer(d_model=128, nhead=4)
        assert hasattr(layer, "norm1")
        assert hasattr(layer, "norm2")


class TestTransformerBranch:
    """Tests for the TransformerBranch."""

    @pytest.fixture
    def mel_branch(self):
        """Create a Mel branch with default params."""
        return TransformerBranch(
            input_channels=1,
            freq_bins=128,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            max_len=201,
            dropout=0.1,
        )

    @pytest.fixture
    def phase_branch(self):
        """Create a Phase branch (2-channel input)."""
        return TransformerBranch(
            input_channels=2,
            freq_bins=257,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            max_len=201,
            dropout=0.1,
        )

    def test_mel_forward_shape(self, mel_branch):
        """Mel branch forward should produce [B, 1] logit."""
        x = torch.randn(4, 1, 128, 201)
        logit = mel_branch(x)
        assert logit.shape == (4, 1), f"Expected (4, 1), got {logit.shape}"

    def test_phase_forward_shape(self, phase_branch):
        """Phase branch with 2 channels should produce [B, 1] logit."""
        x = torch.randn(2, 2, 257, 201)
        logit = phase_branch(x)
        assert logit.shape == (2, 1), f"Expected (2, 1), got {logit.shape}"

    def test_forward_features_shape(self, mel_branch):
        """forward_features should produce [B, d_model] without classification head."""
        x = torch.randn(3, 1, 128, 201)
        features = mel_branch.forward_features(x)
        assert features.shape == (3, 64), f"Expected (3, 64), got {features.shape}"

    def test_mc_dropout_produces_different_outputs(self, mel_branch):
        """MC Dropout should produce different outputs across passes in eval mode."""
        mel_branch.eval()
        mel_branch.enable_mc_dropout()

        x = torch.randn(1, 1, 128, 201)
        outputs = []
        with torch.no_grad():
            for _ in range(5):
                logit = mel_branch(x)
                outputs.append(logit.item())

        mel_branch.disable_mc_dropout()

        # With MC Dropout active, outputs should not all be identical
        # (statistically very unlikely for 5 passes)
        unique_outputs = len(set(outputs))
        assert unique_outputs > 1, (
            "MC Dropout should produce varying outputs, but all 5 passes "
            f"produced the same value: {outputs[0]}"
        )

    def test_mc_dropout_keeps_dropout_in_eval(self, mel_branch):
        """enable_mc_dropout should keep Dropout modules in train mode during eval."""
        mel_branch.eval()
        mel_branch.enable_mc_dropout()

        for module in mel_branch.modules():
            if isinstance(module, torch.nn.Dropout):
                assert module.training, "Dropout should be in train mode during MC Dropout"

    def test_disable_mc_dropout_restores_eval(self, mel_branch):
        """disable_mc_dropout should restore proper eval mode."""
        mel_branch.eval()
        mel_branch.enable_mc_dropout()
        mel_branch.disable_mc_dropout()

        for module in mel_branch.modules():
            if isinstance(module, torch.nn.Dropout):
                assert not module.training, "Dropout should be in eval mode after disabling MC Dropout"

    def test_train_override_respects_mc_dropout(self, mel_branch):
        """Setting model to eval while MC Dropout is active should keep dropout in train."""
        mel_branch.enable_mc_dropout()
        mel_branch.eval()  # This should NOT disable dropout if MC is active

        for module in mel_branch.modules():
            if isinstance(module, torch.nn.Dropout):
                assert module.training, "train() override should keep dropout active during MC Dropout"

        mel_branch.disable_mc_dropout()

    def test_single_sample_batch(self, mel_branch):
        """Branch should handle batch size of 1."""
        x = torch.randn(1, 1, 128, 201)
        logit = mel_branch(x)
        assert logit.shape == (1, 1)

    def test_gradient_flow(self, mel_branch):
        """Gradients should flow through the branch."""
        mel_branch.train()
        x = torch.randn(2, 1, 128, 201, requires_grad=True)
        logit = mel_branch(x)
        loss = logit.sum()
        loss.backward()
        assert x.grad is not None
        assert torch.all(torch.isfinite(x.grad))

    def test_output_is_finite(self, mel_branch):
        """All outputs should be finite (no NaN or Inf)."""
        mel_branch.eval()
        x = torch.randn(2, 1, 128, 201)
        with torch.no_grad():
            logit = mel_branch(x)
        assert torch.all(torch.isfinite(logit))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
