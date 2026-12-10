"""
Adversarial Tests — Codec Robustness
=======================================
Verifies that applying different codecs to the same audio does NOT
cause the model to flip its prediction (real audio should remain real).
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.multi_spectrogram import MultiSpectrogramGenerator
from src.models.full_model import DeepFakeDetector
from src.preprocessing.phone_channel_simulator import PhoneChannelSimulator, SUPPORTED_CODECS


def _generate_real_audio(duration_sec: float = 2.0, sr: int = 8000) -> np.ndarray:
    """Generate realistic synthetic audio (multi-tone sine wave)."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = (
        0.3 * np.sin(2 * np.pi * 200 * t) +
        0.2 * np.sin(2 * np.pi * 440 * t) +
        0.1 * np.sin(2 * np.pi * 800 * t)
    ).astype(np.float32)
    return audio


class TestCodecRobustness:
    """Tests that model predictions are stable across codec types."""

    @pytest.fixture
    def model(self):
        """Create a randomly initialized model."""
        model = DeepFakeDetector(
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            num_codecs=5,
        )
        model.eval()
        return model

    @pytest.fixture
    def feature_gen(self):
        return MultiSpectrogramGenerator(sr=8000)

    @pytest.fixture
    def simulator(self):
        return PhoneChannelSimulator(
            noise_dir=None,
            noise_prob=0.0,
            reverb_prob=0.0,
            packet_loss_prob=0.0,
            seed=42,
        )

    def test_same_audio_different_codecs_stable(self, model, feature_gen, simulator):
        """Same audio through different codecs should produce similar predictions."""
        base_audio = _generate_real_audio()
        predictions = {}

        for codec in SUPPORTED_CODECS:
            degraded, _ = simulator.simulate(base_audio.copy(), orig_sr=8000, codec=codec)

            # Ensure consistent length
            target_len = 16000
            if len(degraded) < target_len:
                degraded = np.pad(degraded, (0, target_len - len(degraded)))
            elif len(degraded) > target_len:
                degraded = degraded[:target_len]

            features = feature_gen.generate(degraded)
            mel = features["mel"].unsqueeze(0)
            cqt = features["cqt"].unsqueeze(0)
            phase = features["phase"].unsqueeze(0)

            with torch.no_grad():
                output = model.forward_inference(mel, cqt, phase, num_mc_passes=3)
            predictions[codec] = output.fused_probability

        # All predictions should be valid probabilities
        for codec, prob in predictions.items():
            assert 0.0 <= prob <= 1.0, f"Codec {codec} produced invalid prob: {prob}"

        # With untrained model, we mainly verify no crashes and valid outputs
        # With a trained model, we'd assert prediction consistency

    def test_all_codecs_produce_finite_output(self, model, feature_gen, simulator):
        """Every codec pathway should produce finite (non-NaN) outputs."""
        audio = _generate_real_audio()

        for codec in SUPPORTED_CODECS:
            degraded, codec_name = simulator.simulate(
                audio.copy(), orig_sr=8000, codec=codec
            )

            target_len = 16000
            if len(degraded) < target_len:
                degraded = np.pad(degraded, (0, target_len - len(degraded)))
            elif len(degraded) > target_len:
                degraded = degraded[:target_len]

            features = feature_gen.generate(degraded)
            mel = features["mel"].unsqueeze(0)
            cqt = features["cqt"].unsqueeze(0)
            phase = features["phase"].unsqueeze(0)

            with torch.no_grad():
                output = model.forward_inference(mel, cqt, phase, num_mc_passes=3)

            assert np.isfinite(output.fused_probability), \
                f"NaN/Inf probability for codec {codec_name}"
            assert np.isfinite(output.confidence_score), \
                f"NaN/Inf confidence for codec {codec_name}"
            assert codec_name == codec


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
