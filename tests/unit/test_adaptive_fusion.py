"""
Unit Tests — Adaptive Fusion Layer (CIA-FG)
=============================================
Tests for src/models/adaptive_fusion.py

Validates the CIA-FG mathematical specification:
  - Fusion weights sum to 1.0
  - High-uncertainty branch gets lower weight
  - Codec gate correctly upweights appropriate branch
  - Fused probability is bounded [0, 1]
  - Confidence derivation is correct
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.models.adaptive_fusion import AdaptiveFusionLayer, FusionOutput


class TestAdaptiveFusionLayer:
    """Tests for the AdaptiveFusionLayer (CIA-FG core)."""

    @pytest.fixture
    def fusion(self):
        return AdaptiveFusionLayer(epsilon=1e-8)

    def _make_inputs(self, means, variances, gates, codec_probs=None):
        """Helper to create test inputs."""
        branch_means = {
            "mel": torch.tensor([[means[0]]]),
            "cqt": torch.tensor([[means[1]]]),
            "phase": torch.tensor([[means[2]]]),
        }
        branch_variances = {
            "mel": torch.tensor([[variances[0]]]),
            "cqt": torch.tensor([[variances[1]]]),
            "phase": torch.tensor([[variances[2]]]),
        }
        gate_weights = torch.tensor([gates]).float()
        if codec_probs is None:
            codec_probs = torch.tensor([[0.3, 0.2, 0.2, 0.2, 0.1]])
        return branch_means, branch_variances, gate_weights, codec_probs

    def test_weights_sum_to_one(self, fusion):
        """Normalized branch weights must sum to 1.0."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.8, 0.6, 0.7],
            variances=[0.01, 0.02, 0.03],
            gates=[0.5, 0.3, 0.2],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        weight_sum = sum(result.branch_weights.values())
        assert abs(weight_sum - 1.0) < 1e-6, f"Weights sum to {weight_sum}, expected 1.0"

    def test_high_uncertainty_branch_gets_lower_weight(self, fusion):
        """Branch with higher variance should get lower weight (inverse variance weighting)."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.7, 0.7, 0.7],
            variances=[0.001, 0.1, 0.001],  # CQT has 100x higher variance
            gates=[1.0 / 3, 1.0 / 3, 1.0 / 3],  # Equal codec gates
        )
        result = fusion.fuse(means, vars_, gates, probs)
        assert result.branch_weights["cqt"] < result.branch_weights["mel"], (
            f"CQT weight ({result.branch_weights['cqt']:.4f}) should be less than "
            f"Mel weight ({result.branch_weights['mel']:.4f}) due to higher uncertainty"
        )
        assert result.branch_weights["cqt"] < result.branch_weights["phase"], (
            f"CQT weight ({result.branch_weights['cqt']:.4f}) should be less than "
            f"Phase weight ({result.branch_weights['phase']:.4f}) due to higher uncertainty"
        )

    def test_codec_gate_upweights_mel_for_g711(self, fusion):
        """When G.711 codec detected, mel branch should be upweighted via CIA-FG gating."""
        # G.711 ulaw + alaw = high → mel gate should be high
        codec_probs = torch.tensor([[0.45, 0.45, 0.03, 0.03, 0.04]])  # Strong G.711
        means, vars_, gates, _ = self._make_inputs(
            means=[0.7, 0.7, 0.7],
            variances=[0.01, 0.01, 0.01],  # Equal variances
            gates=[0.9, 0.07, 0.03],  # Gates derived from G.711 dominance
        )
        result = fusion.fuse(means, vars_, gates, codec_probs)
        assert result.branch_weights["mel"] > result.branch_weights["cqt"]
        assert result.branch_weights["mel"] > result.branch_weights["phase"]

    def test_fused_probability_bounded(self, fusion):
        """Fused probability must be in [0, 1]."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.9, 0.1, 0.5],
            variances=[0.05, 0.05, 0.05],
            gates=[0.5, 0.3, 0.2],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        assert 0.0 <= result.fused_probability <= 1.0, (
            f"Fused probability {result.fused_probability} out of bounds"
        )

    def test_confidence_bounded(self, fusion):
        """Confidence score must be in [0, 1]."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.5, 0.5, 0.5],
            variances=[0.01, 0.01, 0.01],
            gates=[0.33, 0.33, 0.34],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        assert 0.0 <= result.confidence_score <= 1.0

    def test_confidence_is_one_minus_sigma(self, fusion):
        """Confidence = clip(1 - σ_fused, 0, 1)."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.5, 0.5, 0.5],
            variances=[0.01, 0.01, 0.01],
            gates=[0.33, 0.33, 0.34],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        expected_confidence = max(0.0, min(1.0, 1.0 - result.fused_uncertainty))
        assert abs(result.confidence_score - expected_confidence) < 1e-6

    def test_fusion_output_dataclass_fields(self, fusion):
        """FusionOutput should have all required fields."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.5, 0.5, 0.5],
            variances=[0.01, 0.01, 0.01],
            gates=[0.33, 0.33, 0.34],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        assert isinstance(result, FusionOutput)
        assert hasattr(result, "fused_probability")
        assert hasattr(result, "fused_uncertainty")
        assert hasattr(result, "confidence_score")
        assert hasattr(result, "branch_weights")
        assert hasattr(result, "codec_probs")
        assert hasattr(result, "branch_means")
        assert hasattr(result, "branch_variances")

    def test_equal_branches_equal_weights(self, fusion):
        """When all branches have equal variance and equal gates, weights should be equal."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.5, 0.5, 0.5],
            variances=[0.01, 0.01, 0.01],
            gates=[1.0 / 3, 1.0 / 3, 1.0 / 3],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        weights = list(result.branch_weights.values())
        assert abs(weights[0] - weights[1]) < 1e-4
        assert abs(weights[1] - weights[2]) < 1e-4

    def test_zero_variance_gets_max_weight(self, fusion):
        """Branch with near-zero variance should dominate (infinite inverse variance)."""
        means, vars_, gates, probs = self._make_inputs(
            means=[0.8, 0.3, 0.5],
            variances=[1e-10, 0.1, 0.1],  # Mel has near-zero variance
            gates=[0.33, 0.33, 0.34],
        )
        result = fusion.fuse(means, vars_, gates, probs)
        assert result.branch_weights["mel"] > 0.9, (
            f"Mel weight should dominate at {result.branch_weights['mel']:.4f}"
        )

    def test_fuse_batch_shapes(self, fusion):
        """Batch fusion should produce correct output shapes."""
        batch_size = 8
        branch_means = {
            "mel": torch.rand(batch_size, 1),
            "cqt": torch.rand(batch_size, 1),
            "phase": torch.rand(batch_size, 1),
        }
        branch_variances = {
            "mel": torch.rand(batch_size, 1) * 0.1,
            "cqt": torch.rand(batch_size, 1) * 0.1,
            "phase": torch.rand(batch_size, 1) * 0.1,
        }
        gate_weights = torch.rand(batch_size, 3)
        gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True)
        codec_probs = torch.rand(batch_size, 5)

        result = fusion.fuse_batch(branch_means, branch_variances, gate_weights, codec_probs)
        assert result["fused_prob"].shape == (batch_size, 1)
        assert result["fused_sigma"].shape == (batch_size, 1)
        assert result["confidence"].shape == (batch_size, 1)
        assert result["weights"].shape == (batch_size, 3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
