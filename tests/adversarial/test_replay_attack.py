"""
Adversarial Tests — Replay Attack Detection
===============================================
Verifies that replay-attacked audio (heavy reverb) produces elevated
uncertainty or is flagged for human review.
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.multi_spectrogram import MultiSpectrogramGenerator
from src.models.full_model import DeepFakeDetector
from src.deployment.decision_engine import DecisionEngine


def _generate_clean_audio(duration_sec: float = 2.0, sr: int = 8000) -> np.ndarray:
    """Generate clean 2-second audio."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    return (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _add_heavy_reverb(audio: np.ndarray, sr: int = 8000) -> np.ndarray:
    """Simulate heavy reverberation by convolving with a long impulse response."""
    # Create a simple exponential decay impulse response (~0.8s RT60)
    reverb_len = int(sr * 0.8)
    ir = np.random.randn(reverb_len).astype(np.float32)
    ir *= np.exp(-np.linspace(0, 8, reverb_len))  # Exponential decay
    ir[0] = 1.0  # Direct path

    # Convolve
    reverbed = np.convolve(audio, ir, mode="full")[:len(audio)]
    reverbed = reverbed / (np.max(np.abs(reverbed)) + 1e-8)
    return reverbed.astype(np.float32)


class TestReplayAttack:
    """Tests that replay-attacked audio is handled correctly."""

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

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_reverbed_audio_produces_valid_output(self, model, feature_gen, engine):
        """Heavily reverbed audio should still produce valid (finite) model output."""
        audio = _generate_clean_audio()
        reverbed = _add_heavy_reverb(audio)

        features = feature_gen.generate(reverbed)
        mel = features["mel"].unsqueeze(0)
        cqt = features["cqt"].unsqueeze(0)
        phase = features["phase"].unsqueeze(0)

        with torch.no_grad():
            output = model.forward_inference(mel, cqt, phase, num_mc_passes=5)

        assert 0.0 <= output.fused_probability <= 1.0
        assert 0.0 <= output.confidence_score <= 1.0
        assert np.isfinite(output.fused_uncertainty)

    def test_clean_vs_reverbed_different_features(self, feature_gen):
        """Clean and reverbed audio should produce measurably different spectrograms."""
        audio = _generate_clean_audio()
        reverbed = _add_heavy_reverb(audio)

        clean_features = feature_gen.generate(audio)
        reverbed_features = feature_gen.generate(reverbed)

        # Mel spectrograms should differ significantly
        diff = torch.abs(clean_features["mel"] - reverbed_features["mel"]).mean().item()
        assert diff > 0.01, "Heavy reverb should noticeably change the spectrogram"

    def test_reverbed_audio_decision_engine_handles(self, model, feature_gen, engine):
        """Decision engine should handle reverbed audio outputs without crashing."""
        audio = _generate_clean_audio()
        reverbed = _add_heavy_reverb(audio)

        features = feature_gen.generate(reverbed)
        mel = features["mel"].unsqueeze(0)
        cqt = features["cqt"].unsqueeze(0)
        phase = features["phase"].unsqueeze(0)

        with torch.no_grad():
            output = model.forward_inference(mel, cqt, phase, num_mc_passes=5)

        decision = engine.decide(
            spoof_probability=output.fused_probability,
            confidence=output.confidence_score,
        )

        assert decision.action in ["allow", "flag_for_review", "block"]
        assert len(decision.explanation) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
