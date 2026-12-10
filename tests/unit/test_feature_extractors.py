"""
Unit Tests — Feature Extractors
=================================
Tests for Mel, CQT, and Phase spectrogram extractors.
"""

import numpy as np
import pytest
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.features.mel_extractor import MelExtractor
from src.features.cqt_extractor import CQTExtractor
from src.features.phase_extractor import PhaseExtractor
from src.features.multi_spectrogram import MultiSpectrogramGenerator


def _generate_test_audio(duration_sec: float = 2.0, sr: int = 8000) -> np.ndarray:
    """Generate a sine wave test signal."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class TestMelExtractor:
    def test_output_shape(self):
        audio = _generate_test_audio()
        extractor = MelExtractor()
        result = extractor(audio)
        assert result.shape == (1, 128, 201), f"Got {result.shape}"

    def test_output_range(self):
        audio = _generate_test_audio()
        result = MelExtractor()(audio)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_dtype(self):
        audio = _generate_test_audio()
        result = MelExtractor()(audio)
        assert result.dtype.is_floating_point

    def test_silent_audio(self):
        audio = np.zeros(16000, dtype=np.float32)
        result = MelExtractor()(audio)
        assert result.shape == (1, 128, 201)

    def test_short_audio_padded(self):
        audio = _generate_test_audio(duration_sec=0.5)  # 4000 samples
        result = MelExtractor()(audio)
        assert result.shape == (1, 128, 201)  # Time axis padded


class TestCQTExtractor:
    def test_output_shape(self):
        audio = _generate_test_audio()
        result = CQTExtractor()(audio)
        assert result.shape == (1, 84, 201), f"Got {result.shape}"

    def test_output_range(self):
        audio = _generate_test_audio()
        result = CQTExtractor()(audio)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_dtype(self):
        audio = _generate_test_audio()
        result = CQTExtractor()(audio)
        assert result.dtype.is_floating_point


class TestPhaseExtractor:
    def test_output_shape(self):
        audio = _generate_test_audio()
        result = PhaseExtractor()(audio)
        assert result.shape == (2, 257, 201), f"Got {result.shape}"

    def test_output_channels(self):
        audio = _generate_test_audio()
        result = PhaseExtractor()(audio)
        # Channel 0: unwrapped phase in [-1, 1]
        assert result[0].min() >= -1.0 - 1e-5
        assert result[0].max() <= 1.0 + 1e-5
        # Channel 1: group delay in [-1, 1]
        assert result[1].min() >= -1.0 - 1e-5
        assert result[1].max() <= 1.0 + 1e-5

    def test_dtype(self):
        audio = _generate_test_audio()
        result = PhaseExtractor()(audio)
        assert result.dtype.is_floating_point


class TestMultiSpectrogramGenerator:
    def test_all_shapes(self):
        audio = _generate_test_audio()
        gen = MultiSpectrogramGenerator()
        result = gen.generate(audio)
        assert "mel" in result
        assert "cqt" in result
        assert "phase" in result
        assert result["mel"].shape == (1, 128, 201)
        assert result["cqt"].shape == (1, 84, 201)
        assert result["phase"].shape == (2, 257, 201)

    def test_batch_generate(self):
        audio_list = [_generate_test_audio() for _ in range(4)]
        gen = MultiSpectrogramGenerator()
        result = gen.batch_generate(audio_list)
        assert result["mel"].shape == (4, 1, 128, 201)
        assert result["cqt"].shape == (4, 1, 84, 201)
        assert result["phase"].shape == (4, 2, 257, 201)

    def test_empty_batch(self):
        gen = MultiSpectrogramGenerator()
        result = gen.batch_generate([])
        assert result["mel"].shape[0] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
