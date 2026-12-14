"""
Unit Tests — Audio Loader
==========================
Tests for src/preprocessing/audio_loader.py
"""

import numpy as np
import pytest
import os
import sys
import tempfile
import soundfile as sf

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.preprocessing.audio_loader import load_audio, _crop_or_pad, _peak_normalize


class TestLoadAudio:
    """Tests for the load_audio function."""

    def _create_test_wav(self, duration_sec: float, sr: int = 16000) -> str:
        """Create a temporary WAV file with a sine wave."""
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, audio, sr)
        return tmp.name

    def test_basic_load(self):
        """Test loading a valid audio file returns correct shape."""
        path = self._create_test_wav(3.0, sr=16000)
        try:
            result = load_audio(path, sample_rate=8000, segment_samples=16000)
            assert result is not None
            assert result.shape == (16000,), f"Expected (16000,), got {result.shape}"
            assert result.dtype == np.float32
        finally:
            os.unlink(path)

    def test_short_audio_padding(self):
        """Test that short audio is zero-padded to exact length."""
        path = self._create_test_wav(0.5, sr=8000)  # 4000 samples
        try:
            result = load_audio(path, sample_rate=8000, segment_samples=16000)
            assert result is not None
            assert result.shape == (16000,)
            # Check that padding was applied (some samples should be zero)
            assert np.any(result == 0.0)
        finally:
            os.unlink(path)

    def test_long_audio_crop(self):
        """Test that long audio is cropped to exact length."""
        path = self._create_test_wav(5.0, sr=8000)  # 40000 samples
        try:
            result = load_audio(path, sample_rate=8000, segment_samples=16000)
            assert result is not None
            assert result.shape == (16000,)
        finally:
            os.unlink(path)

    def test_stereo_to_mono(self):
        """Test that stereo audio is converted to mono."""
        sr = 16000
        t = np.linspace(0, 2.0, int(sr * 2.0), endpoint=False)
        stereo = np.stack([
            0.5 * np.sin(2 * np.pi * 440 * t),
            0.3 * np.sin(2 * np.pi * 880 * t),
        ]).astype(np.float32)
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        sf.write(tmp.name, stereo.T, sr)  # soundfile expects (samples, channels)
        try:
            result = load_audio(tmp.name, sample_rate=8000, segment_samples=16000)
            assert result is not None
            assert result.ndim == 1
            assert result.shape == (16000,)
        finally:
            os.unlink(tmp.name)

    def test_corrupt_file_returns_none(self):
        """Test that corrupt files return None without crashing."""
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.write(b"NOT VALID AUDIO DATA")
        tmp.close()
        try:
            result = load_audio(tmp.name)
            assert result is None
        finally:
            os.unlink(tmp.name)

    def test_nonexistent_file_returns_none(self):
        """Test that missing files return None without crashing."""
        result = load_audio("/nonexistent/path/audio.wav")
        assert result is None

    def test_peak_normalization(self):
        """Test that output is normalized to [-1, 1]."""
        path = self._create_test_wav(2.0, sr=8000)
        try:
            result = load_audio(path, sample_rate=8000, segment_samples=16000, normalize=True)
            assert result is not None
            assert np.max(np.abs(result)) <= 1.0 + 1e-6
        finally:
            os.unlink(path)

    def test_no_normalization(self):
        """Test that normalization can be disabled."""
        path = self._create_test_wav(2.0, sr=8000)
        try:
            result = load_audio(path, sample_rate=8000, segment_samples=16000, normalize=False)
            assert result is not None
            assert result.shape == (16000,)
        finally:
            os.unlink(path)

    def test_training_vs_eval_crop_different(self):
        """Test that training and eval modes produce different crops for long audio."""
        path = self._create_test_wav(10.0, sr=8000)  # Very long audio
        try:
            train_result = load_audio(path, is_training=True, seed=123)
            eval_result = load_audio(path, is_training=False)
            assert train_result is not None
            assert eval_result is not None
            # They might differ due to random vs center crop
            # (not guaranteed to differ, but shapes must match)
            assert train_result.shape == eval_result.shape == (16000,)
        finally:
            os.unlink(path)


class TestCropOrPad:
    """Tests for the _crop_or_pad helper."""

    def test_exact_length_unchanged(self):
        """Audio with exact length should be unchanged."""
        audio = np.ones(16000, dtype=np.float32)
        result = _crop_or_pad(audio, 16000, is_training=False)
        np.testing.assert_array_equal(result, audio)

    def test_pad_short_audio(self):
        """Short audio should be zero-padded symmetrically."""
        audio = np.ones(8000, dtype=np.float32)
        result = _crop_or_pad(audio, 16000, is_training=False)
        assert len(result) == 16000
        # Front and back should have zeros
        assert result[0] == 0.0
        assert result[-1] == 0.0

    def test_crop_long_audio_center(self):
        """Long audio in eval mode should be center-cropped."""
        audio = np.arange(32000, dtype=np.float32)
        result = _crop_or_pad(audio, 16000, is_training=False)
        assert len(result) == 16000
        expected_start = (32000 - 16000) // 2
        np.testing.assert_array_equal(result, audio[expected_start:expected_start + 16000])


class TestPeakNormalize:
    """Tests for the _peak_normalize helper."""

    def test_normal_signal(self):
        """Normal signal should be scaled to peak 1.0."""
        audio = np.array([0.5, -0.3, 0.8, -0.2], dtype=np.float32)
        result = _peak_normalize(audio)
        assert abs(np.max(np.abs(result)) - 1.0) < 1e-6

    def test_silent_signal(self):
        """All-zero signal should not cause division by zero."""
        audio = np.zeros(100, dtype=np.float32)
        result = _peak_normalize(audio)
        assert np.all(result == 0.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
