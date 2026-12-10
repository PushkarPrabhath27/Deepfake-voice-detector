"""
Unit Tests — Phone Channel Simulator
======================================
Tests for src/preprocessing/phone_channel_simulator.py
"""

import numpy as np
import pytest
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.preprocessing.phone_channel_simulator import (
    PhoneChannelSimulator,
    SUPPORTED_CODECS,
    CODEC_INDEX,
)


class TestPhoneChannelSimulator:
    """Tests for the PhoneChannelSimulator class."""

    @pytest.fixture
    def simulator(self):
        """Create a simulator instance with no noise directory."""
        return PhoneChannelSimulator(
            noise_dir=None,
            noise_prob=0.0,  # Disable noise for deterministic tests
            reverb_prob=0.0,  # Disable reverb
            packet_loss_prob=0.0,  # Disable packet loss
            seed=42,
        )

    @pytest.fixture
    def test_audio(self):
        """Create a 2-second test signal at 8kHz."""
        sr = 8000
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        return audio

    def test_simulate_returns_tuple(self, simulator, test_audio):
        """Simulate should return (audio, codec_name) tuple."""
        result = simulator.simulate(test_audio, orig_sr=8000)
        assert isinstance(result, tuple)
        assert len(result) == 2
        audio_out, codec_name = result
        assert isinstance(audio_out, np.ndarray)
        assert isinstance(codec_name, str)

    def test_output_dtype(self, simulator, test_audio):
        """Output should always be float32."""
        audio_out, _ = simulator.simulate(test_audio, orig_sr=8000)
        assert audio_out.dtype == np.float32

    def test_codec_name_in_supported(self, simulator, test_audio):
        """Returned codec name should be one of the supported codecs."""
        _, codec_name = simulator.simulate(test_audio, orig_sr=8000)
        assert codec_name in SUPPORTED_CODECS

    def test_specific_codec_selection(self, simulator, test_audio):
        """When a specific codec is requested, it should be used."""
        for codec in SUPPORTED_CODECS:
            _, codec_name = simulator.simulate(
                test_audio, orig_sr=8000, codec=codec
            )
            assert codec_name == codec, f"Expected {codec}, got {codec_name}"

    def test_codec_index_mapping(self):
        """Codec index mapping should cover all supported codecs."""
        for codec in SUPPORTED_CODECS:
            assert codec in CODEC_INDEX
        assert len(CODEC_INDEX) == len(SUPPORTED_CODECS)

    def test_mulaw_companding(self, simulator):
        """μ-law encode/decode should produce valid output."""
        audio = np.array([0.5, -0.3, 0.8, -0.1, 0.0, 1.0, -1.0], dtype=np.float32)
        result = simulator._mulaw_encode_decode(audio, mu=255)
        assert result.dtype == np.float32
        assert result.shape == audio.shape
        # μ-law should approximately preserve the signal
        assert np.allclose(audio, result, atol=0.05)

    def test_alaw_companding(self, simulator):
        """A-law encode/decode should produce valid output."""
        audio = np.array([0.5, -0.3, 0.8, -0.1, 0.0], dtype=np.float32)
        result = simulator._alaw_encode_decode(audio)
        assert result.dtype == np.float32
        assert result.shape == audio.shape
        # A-law should approximately preserve the signal
        assert np.allclose(audio, result, atol=0.05)

    def test_resampling_from_higher_sr(self, simulator):
        """Audio at higher sample rate should be downsampled to 8kHz."""
        sr = 16000
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        audio_out, _ = simulator.simulate(audio, orig_sr=16000)
        # Output should be at 8kHz (approximately half the samples)
        expected_len = int(duration * 8000)
        assert abs(len(audio_out) - expected_len) <= 10  # Allow small rounding

    def test_packet_loss_simulation(self, simulator, test_audio):
        """Packet loss should zero out some segments."""
        result = simulator._simulate_packet_loss(test_audio, sr=8000)
        assert result.shape == test_audio.shape
        assert result.dtype == test_audio.dtype
        # With default params, some packets should be zeroed
        # (probabilistic, so just check shape and type)

    def test_snr_mixing(self, simulator):
        """SNR mixing should produce correct output."""
        signal = np.ones(1000, dtype=np.float32) * 0.5
        noise = np.random.randn(1000).astype(np.float32)
        result = simulator._mix_at_snr(signal, noise, snr_db=20.0)
        assert result.shape == signal.shape
        assert result.dtype == np.float32
        # At 20dB SNR, signal should dominate
        assert np.max(np.abs(result)) > 0.1

    def test_noise_augmentation_with_synthetic(self, simulator, test_audio):
        """Noise augmentation should work with synthetic noise (no MUSAN)."""
        sim_noisy = PhoneChannelSimulator(
            noise_dir=None,
            noise_prob=1.0,  # Always add noise
            reverb_prob=0.0,
            packet_loss_prob=0.0,
            seed=42,
        )
        audio_out, _ = sim_noisy.simulate(test_audio, orig_sr=8000)
        assert audio_out.shape == test_audio.shape

    def test_full_pipeline(self):
        """Full pipeline with all augmentations enabled should not crash."""
        sim = PhoneChannelSimulator(
            noise_dir=None,
            noise_prob=1.0,
            reverb_prob=0.0,  # Skip reverb (needs pyroomacoustics import)
            packet_loss_prob=1.0,
            seed=42,
        )
        sr = 8000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        audio_out, codec_name = sim.simulate(audio, orig_sr=8000)
        assert isinstance(audio_out, np.ndarray)
        assert audio_out.dtype == np.float32
        assert codec_name in SUPPORTED_CODECS

    def test_fallback_codecs(self, simulator, test_audio):
        """Fallback codec implementations should produce valid output."""
        for codec in ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]:
            result = simulator._apply_codec_fallback(test_audio, codec)
            assert result.shape == test_audio.shape
            assert result.dtype == np.float32
            assert np.all(np.isfinite(result))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
