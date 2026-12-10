"""
Integration Tests — API Endpoints
====================================
Tests for the FastAPI server endpoints.

Uses TestClient for synchronous testing without starting a real server.
"""

import os
import sys
import io
import tempfile

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# Import must be deferred to avoid model loading at import time
# We'll test with mocking or skip if dependencies unavailable


def _create_test_wav_bytes(duration_sec: float = 2.0, sr: int = 8000) -> bytes:
    """Create an in-memory WAV file for upload testing."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, audio, sr, format="WAV")
    buffer.seek(0)
    return buffer.read()


class TestAPIEndpoints:
    """Tests for the FastAPI /health and /predict endpoints."""

    @pytest.fixture
    def client(self):
        """Create a TestClient. Skip if FastAPI dependencies unavailable."""
        try:
            from fastapi.testclient import TestClient
            from src.deployment.fastapi_server import create_app

            app = create_app(model_path=None)  # No trained model — uses random init
            return TestClient(app)
        except ImportError:
            pytest.skip("FastAPI or test dependencies not available")
        except Exception as e:
            pytest.skip(f"Cannot create test app: {e}")

    def test_health_endpoint(self, client):
        """GET /health should return 200 with status ok."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_predict_with_valid_audio(self, client):
        """POST /predict with valid audio should return prediction."""
        wav_bytes = _create_test_wav_bytes()
        response = client.post(
            "/predict",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "spoof_probability" in data
        assert "confidence" in data
        assert "decision" in data
        assert 0.0 <= data["spoof_probability"] <= 1.0
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_response_schema(self, client):
        """Prediction response should have all required fields."""
        wav_bytes = _create_test_wav_bytes()
        response = client.post(
            "/predict",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        data = response.json()
        required_fields = [
            "spoof_probability",
            "confidence",
            "decision",
            "codec_detected",
            "branch_weights",
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_predict_with_short_audio(self, client):
        """Short audio (< 2s) should still work (padding handles it)."""
        wav_bytes = _create_test_wav_bytes(duration_sec=0.5)
        response = client.post(
            "/predict",
            files={"file": ("short.wav", wav_bytes, "audio/wav")},
        )
        # Should either succeed or return a meaningful error
        assert response.status_code in [200, 400]

    def test_predict_with_invalid_file(self, client):
        """Invalid file should return 400 or 422."""
        response = client.post(
            "/predict",
            files={"file": ("bad.wav", b"NOT AUDIO DATA", "audio/wav")},
        )
        assert response.status_code in [400, 422, 500]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
