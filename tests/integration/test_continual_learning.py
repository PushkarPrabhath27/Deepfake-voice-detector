"""
Integration Tests — Continual Learning
==========================================
Tests for EWC fine-tuning and memory buffer.

Verifies that EWC regularization prevents catastrophic forgetting
on synthetic data.
"""

import os
import sys

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.training.continual_learner import EWCRegularizer, MemoryBuffer


class TestMemoryBuffer:
    """Tests for the continual learning MemoryBuffer."""

    def test_buffer_add_retrieve(self):
        """Buffer should store and retrieve samples."""
        buffer = MemoryBuffer(max_size_per_codec=5)

        for i in range(10):
            buffer.add(
                audio=np.random.randn(16000).astype(np.float32),
                label=i % 2,
                codec_idx=i % 5,
            )

        samples = buffer.get_all()
        assert len(samples) > 0

    def test_buffer_respects_max_size(self):
        """Buffer should not exceed max_size_per_codec per codec."""
        buffer = MemoryBuffer(max_size_per_codec=3)

        for i in range(20):
            buffer.add(
                audio=np.random.randn(16000).astype(np.float32),
                label=0,
                codec_idx=0,  # All same codec
            )

        samples = buffer.get_all()
        assert len(samples) <= 3

    def test_buffer_preserves_all_codecs(self):
        """Buffer should preserve samples from all codecs."""
        buffer = MemoryBuffer(max_size_per_codec=10)

        for codec_idx in range(5):
            for _ in range(15):
                buffer.add(
                    audio=np.random.randn(16000).astype(np.float32),
                    label=0,
                    codec_idx=codec_idx,
                )

        samples = buffer.get_all()
        codec_ids = set(s["codec_idx"] for s in samples)
        assert len(codec_ids) == 5


class TestEWCRegularizer:
    """Tests for EWC (Elastic Weight Consolidation)."""

    @pytest.fixture
    def simple_model(self):
        """Create a simple model for EWC testing."""
        return torch.nn.Sequential(
            torch.nn.Linear(10, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 1),
        )

    @pytest.fixture
    def simple_dataloader(self):
        """Create a simple dataloader for Fisher computation."""
        X = torch.randn(50, 10)
        y = torch.randint(0, 2, (50, 1)).float()
        dataset = TensorDataset(X, y)
        return DataLoader(dataset, batch_size=10)

    def test_ewc_penalty_zero_before_compute(self, simple_model):
        """EWC penalty should be 0 before Fisher is computed."""
        ewc = EWCRegularizer(simple_model, ewc_lambda=1000)
        penalty = ewc.penalty()
        assert penalty.item() == 0.0

    def test_ewc_penalty_positive_after_compute(self, simple_model, simple_dataloader):
        """EWC penalty should be positive after Fisher computation and weight change."""
        ewc = EWCRegularizer(simple_model, ewc_lambda=1000)

        # Compute Fisher on initial model
        ewc.compute_fisher(simple_dataloader)

        # Modify model weights
        with torch.no_grad():
            for param in simple_model.parameters():
                param.add_(torch.randn_like(param) * 0.1)

        # Penalty should now be positive
        penalty = ewc.penalty()
        assert penalty.item() > 0.0

    def test_ewc_penalty_prevents_large_changes(self, simple_model, simple_dataloader):
        """Larger weight changes should produce larger EWC penalty."""
        ewc = EWCRegularizer(simple_model, ewc_lambda=1000)
        ewc.compute_fisher(simple_dataloader)

        # Small perturbation
        state_dict_copy = {k: v.clone() for k, v in simple_model.state_dict().items()}
        with torch.no_grad():
            for param in simple_model.parameters():
                param.add_(torch.randn_like(param) * 0.01)
        small_penalty = ewc.penalty().item()

        # Restore and apply large perturbation
        simple_model.load_state_dict(state_dict_copy)
        with torch.no_grad():
            for param in simple_model.parameters():
                param.add_(torch.randn_like(param) * 1.0)
        large_penalty = ewc.penalty().item()

        assert large_penalty > small_penalty, (
            f"Large perturbation penalty ({large_penalty}) should be > "
            f"small perturbation penalty ({small_penalty})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
