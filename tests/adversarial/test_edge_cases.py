"""
Adversarial Tests — Edge Cases
================================
Tests for extreme, degenerate, and boundary-condition inputs:
  - All-silence audio
  - Clipped (max amplitude) audio
  - Very short audio (0.5s)
  - Audio with DC offset
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.multi_spectrogram import MultiSpectrogramGenerator
from src.models.full_model import DeepFakeDetector


class TestEdgeCases:
    """Tests that the model handles edge-case inputs gracefully."""

    @pytest.fixture
    def model(self):
        model = DeepFakeDetector(
            d_model=64, nhead=4, num_layers=2,
            dim_feedforward=128, dropout=0.1, num_codecs=5,
        )
        model.eval()
        return model

    @pytest.fixture
    def feature_gen(self):
        return MultiSpectrogramGenerator(sr=8000)

    def _run_pipeline(self, model, feature_gen, audio):
        """Helper: features → model inference, returns FusionOutput."""
        # Ensure correct length
        target_len = 16000
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        elif len(audio) > target_len:
            audio = audio[:target_len]

        features = feature_gen.generate(audio)
        mel = features["mel"].unsqueeze(0)
        cqt = features["cqt"].unsqueeze(0)
        phase = features["phase"].unsqueeze(0)

        with torch.no_grad():
            return model.forward_inference(mel, cqt, phase, num_mc_passes=3)

    def test_all_silence(self, model, feature_gen):
        """All-silence audio should not crash and produce valid output."""
        audio = np.zeros(16000, dtype=np.float32)
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0
        assert 0.0 <= output.confidence_score <= 1.0
        assert np.isfinite(output.fused_uncertainty)

    def test_clipped_audio_max_amplitude(self, model, feature_gen):
        """Max amplitude (clipped) audio should not produce NaN/Inf."""
        audio = np.ones(16000, dtype=np.float32)  # All 1.0
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0
        assert np.isfinite(output.fused_uncertainty)

    def test_negative_clipped_audio(self, model, feature_gen):
        """Negative clipping should not crash."""
        audio = -np.ones(16000, dtype=np.float32)
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0

    def test_very_short_audio(self, model, feature_gen):
        """Very short audio (0.5s = 4000 samples) should be padded and work."""
        audio = (0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, 4000))).astype(np.float32)
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0

    def test_dc_offset_audio(self, model, feature_gen):
        """Audio with large DC offset should not cause issues."""
        t = np.linspace(0, 2.0, 16000, endpoint=False)
        audio = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.5).astype(np.float32)  # DC offset
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0
        assert np.isfinite(output.fused_uncertainty)

    def test_impulse_signal(self, model, feature_gen):
        """Single impulse signal should not crash."""
        audio = np.zeros(16000, dtype=np.float32)
        audio[8000] = 1.0  # Single click
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0

    def test_white_noise(self, model, feature_gen):
        """Pure white noise should produce valid output."""
        np.random.seed(42)
        audio = np.random.randn(16000).astype(np.float32)
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0
        assert 0.0 <= output.confidence_score <= 1.0

    def test_alternating_samples(self, model, feature_gen):
        """Alternating +1/-1 samples (highest frequency) should not crash."""
        audio = np.array([1.0, -1.0] * 8000, dtype=np.float32)
        output = self._run_pipeline(model, feature_gen, audio)

        assert 0.0 <= output.fused_probability <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
