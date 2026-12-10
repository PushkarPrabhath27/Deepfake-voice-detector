"""
Integration Tests — Full Pipeline
====================================
Tests for the complete audio → feature → model → decision pipeline.

Uses synthetic audio to verify end-to-end data flow without requiring
trained model weights (uses randomly initialized model).
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.preprocessing.audio_loader import load_audio
from src.features.multi_spectrogram import MultiSpectrogramGenerator
from src.models.full_model import DeepFakeDetector
from src.deployment.decision_engine import DecisionEngine, RiskLevel


def _generate_synthetic_audio(duration_sec: float = 2.0, sr: int = 8000) -> np.ndarray:
    """Generate a 2-second sine wave at 8kHz for testing."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class TestFullPipeline:
    """Integration test: audio → features → model → decision."""

    @pytest.fixture
    def model(self):
        """Create a randomly initialized DeepFakeDetector."""
        return DeepFakeDetector(
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            num_codecs=5,
        )

    @pytest.fixture
    def feature_gen(self):
        return MultiSpectrogramGenerator(sr=8000)

    @pytest.fixture
    def engine(self):
        return DecisionEngine()

    def test_full_pipeline_runs_without_error(self, model, feature_gen, engine):
        """Full pipeline from audio to decision should complete without errors."""
        audio = _generate_synthetic_audio()

        # Step 1: Feature extraction
        features = feature_gen.generate(audio)
        mel = features["mel"].unsqueeze(0)     # [1, 1, 128, 201]
        cqt = features["cqt"].unsqueeze(0)     # [1, 1, 84, 201]
        phase = features["phase"].unsqueeze(0)  # [1, 2, 257, 201]

        # Step 2: Model inference
        model.eval()
        with torch.no_grad():
            fusion_output = model.forward_inference(mel, cqt, phase, num_mc_passes=3)

        # Step 3: Decision
        decision = engine.decide(
            spoof_probability=fusion_output.fused_probability,
            confidence=fusion_output.confidence_score,
            codec_probs=fusion_output.codec_probs,
            branch_weights=fusion_output.branch_weights,
        )

        # Verify all outputs are valid
        assert 0.0 <= fusion_output.fused_probability <= 1.0
        assert 0.0 <= fusion_output.confidence_score <= 1.0
        assert decision.action in ["allow", "flag_for_review", "block"]
        assert isinstance(decision.risk_level, RiskLevel)
        assert len(decision.explanation) > 0

    def test_all_feature_shapes_correct(self, feature_gen):
        """Feature extraction should produce correct tensor shapes."""
        audio = _generate_synthetic_audio()
        features = feature_gen.generate(audio)

        assert features["mel"].shape == (1, 128, 201)
        assert features["cqt"].shape == (1, 84, 201)
        assert features["phase"].shape == (2, 257, 201)

    def test_model_training_forward(self, model):
        """Model training forward should produce all required outputs."""
        mel = torch.randn(2, 1, 128, 201)
        cqt = torch.randn(2, 1, 84, 201)
        phase = torch.randn(2, 2, 257, 201)

        model.train()
        outputs = model.forward_train(mel, cqt, phase)

        assert "logit_mel" in outputs
        assert "logit_cqt" in outputs
        assert "logit_phase" in outputs
        assert "codec_probs" in outputs
        assert outputs["logit_mel"].shape == (2, 1)
        assert outputs["logit_cqt"].shape == (2, 1)
        assert outputs["logit_phase"].shape == (2, 1)
        assert outputs["codec_probs"].shape == (2, 5)

    def test_codec_detection_in_pipeline(self, model, feature_gen, engine):
        """Pipeline should detect and report codec type."""
        audio = _generate_synthetic_audio()
        features = feature_gen.generate(audio)
        mel = features["mel"].unsqueeze(0)
        cqt = features["cqt"].unsqueeze(0)
        phase = features["phase"].unsqueeze(0)

        model.eval()
        with torch.no_grad():
            output = model.forward_inference(mel, cqt, phase, num_mc_passes=3)

        decision = engine.decide(
            spoof_probability=output.fused_probability,
            confidence=output.confidence_score,
            codec_probs=output.codec_probs,
        )

        # Codec info should be populated
        assert "detected_codec" in decision.codec_info
        codec_names = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]
        assert decision.codec_info["detected_codec"] in codec_names

    def test_branch_weights_sum_to_one(self, model, feature_gen):
        """Branch weights in fusion should sum to 1.0."""
        audio = _generate_synthetic_audio()
        features = feature_gen.generate(audio)
        mel = features["mel"].unsqueeze(0)
        cqt = features["cqt"].unsqueeze(0)
        phase = features["phase"].unsqueeze(0)

        model.eval()
        with torch.no_grad():
            output = model.forward_inference(mel, cqt, phase, num_mc_passes=3)

        weight_sum = sum(output.branch_weights.values())
        assert abs(weight_sum - 1.0) < 1e-5, f"Branch weights sum to {weight_sum}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
