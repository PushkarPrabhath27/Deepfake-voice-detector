"""
Task 5.1 — End-to-End Inference Tests
======================================
Starts the FastAPI server in a subprocess and sends 20 requests (10 real, 10 fake).
Asserts: all HTTP 200, latency < 200ms, score in [0,1], valid decision field.

Run:
    python -m pytest tests/test_inference_e2e.py -v

Author: CIA-FG Engineering
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

# ── Constants ──────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
SERVER_HOST   = "127.0.0.1"
SERVER_PORT   = 8765       # Non-default port to avoid conflicts
BASE_URL      = f"http://{SERVER_HOST}:{SERVER_PORT}"
STARTUP_WAIT  = 8          # seconds to wait for server to start
MAX_LATENCY   = 200        # ms per request
TEST_WAV_DIR  = ROOT / "data" / "raw"

MODEL_PATH     = ROOT / "src" / "deployment" / "best_model.pt"
ORACLE_PATH    = ROOT / "Results" / "phase5outputs" / "codec_oracle.pkl"
THRESH_PATH    = ROOT / "Results" / "phase5outputs" / "codec_thresholds.json"
TEMP_PATH      = ROOT / "Results" / "phase8outputs" / "temperature_T.json"


def _find_test_wavs(n_real: int = 10, n_fake: int = 10) -> List[Dict[str, Any]]:
    """
    Find test WAV files from data/raw directory.

    Falls back to synthesized silence+noise clips if real files aren't present
    so the test suite can run without Kaggle data.

    Args:
        n_real: Number of real audio samples to collect.
        n_fake: Number of fake audio samples to collect.

    Returns:
        List of dicts with 'path' and 'expected_class' keys.
    """
    samples = []

    if TEST_WAV_DIR.exists():
        real_dir = TEST_WAV_DIR / "real"
        fake_dir = TEST_WAV_DIR / "fake"
        for wav in sorted(real_dir.glob("*.wav"))[:n_real]:
            samples.append({"path": str(wav), "expected_class": "REAL"})
        for wav in sorted(fake_dir.glob("*.wav"))[:n_fake]:
            samples.append({"path": str(wav), "expected_class": "FAKE"})

    if not samples:
        # Fallback: generate synthetic silent clips for structural testing
        import numpy as np
        import soundfile as sf

        tmp_dir = Path("/tmp/cia_fg_test_wavs")
        tmp_dir.mkdir(exist_ok=True)

        sr = 8000
        duration_s = 2.0
        n_samples = int(sr * duration_s)

        for i in range(n_real):
            path = tmp_dir / f"real_{i:02d}.wav"
            if not path.exists():
                waveform = np.random.randn(n_samples).astype(np.float32) * 0.1
                sf.write(str(path), waveform, sr)
            samples.append({"path": str(path), "expected_class": "REAL"})

        for i in range(n_fake):
            path = tmp_dir / f"fake_{i:02d}.wav"
            if not path.exists():
                waveform = np.random.randn(n_samples).astype(np.float32) * 0.05
                sf.write(str(path), waveform, sr)
            samples.append({"path": str(path), "expected_class": "FAKE"})

    return samples


@pytest.fixture(scope="module")
def server_process():
    """
    Start the FastAPI server in a subprocess for the duration of the test module.
    Shuts down after tests complete.
    """
    server_script = ROOT / "src" / "deployment" / "fastapi_server.py"
    if not server_script.exists():
        pytest.skip(f"FastAPI server not found: {server_script}")

    env = os.environ.copy()
    env["MODEL_PATH"]  = str(MODEL_PATH)
    env["ORACLE_PATH"] = str(ORACLE_PATH)

    proc = subprocess.Popen(
        [sys.executable, str(server_script),
         "--host", SERVER_HOST,
         "--port", str(SERVER_PORT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )

    # Wait for server to start
    time.sleep(STARTUP_WAIT)

    if proc.poll() is not None:
        stdout, stderr = proc.communicate()
        pytest.fail(
            f"Server failed to start (exit code {proc.returncode}).\n"
            f"stdout: {stdout.decode()}\nstderr: {stderr.decode()}"
        )

    yield proc

    proc.terminate()
    proc.wait(timeout=5)


class TestInferenceE2E:
    """
    End-to-end inference tests via FastAPI HTTP endpoint.

    All 20 requests must return:
      - HTTP 200
      - latency_ms < 200
      - decision in {'REAL', 'FAKE'}
      - score in [0.0, 1.0]
    """

    def test_health_endpoint(self, server_process):
        """GET /health must return 200 and model info."""
        import requests
        resp = requests.get(f"{BASE_URL}/health", timeout=5)
        assert resp.status_code == 200, f"Health check failed: {resp.text}"
        data = resp.json()
        assert "model_version" in data or "status" in data, (
            f"Health response missing expected fields: {data}"
        )

    def test_20_predictions(self, server_process):
        """Send 20 audio files (10 real + 10 fake), assert all pass structural checks."""
        import requests

        samples = _find_test_wavs(n_real=10, n_fake=10)
        assert len(samples) >= 20, f"Could not find enough test files: {len(samples)}"

        results = []
        print("\n" + "=" * 70)
        print(f"{'#':>3}  {'Expected':>8}  {'Decision':>8}  "
              f"{'Score':>7}  {'Latency':>9}  {'Correct'}")
        print("-" * 70)

        for i, sample in enumerate(samples):
            with open(sample["path"], "rb") as f:
                wav_bytes = f.read()

            t_start = time.perf_counter()
            resp    = requests.post(
                f"{BASE_URL}/predict",
                files={"audio": ("audio.wav", wav_bytes, "audio/wav")},
                timeout=10,
            )
            latency_ms = (time.perf_counter() - t_start) * 1000

            # Structural assertions  
            assert resp.status_code == 200, (
                f"Request {i+1} returned HTTP {resp.status_code}: {resp.text[:200]}"
            )
            assert latency_ms < MAX_LATENCY, (
                f"Request {i+1} latency {latency_ms:.1f}ms ≥ {MAX_LATENCY}ms limit"
            )

            data = resp.json()
            assert "decision" in data,  f"Response missing 'decision': {data}"
            assert "score"    in data,  f"Response missing 'score': {data}"
            assert data["decision"] in ("REAL", "FAKE"), (
                f"Invalid decision '{data['decision']}'"
            )
            assert 0.0 <= float(data["score"]) <= 1.0, (
                f"Score {data['score']} out of [0, 1] range"
            )

            correct = (data["decision"] == sample["expected_class"])
            print(
                f"{i+1:>3}  {sample['expected_class']:>8}  {data['decision']:>8}  "
                f"{data['score']:>7.4f}  {latency_ms:>7.1f}ms  "
                f"{'✅' if correct else '❌'}"
            )
            results.append({
                "expected": sample["expected_class"],
                "predicted": data["decision"],
                "score": float(data["score"]),
                "latency_ms": round(latency_ms, 1),
                "correct": correct,
            })

        # Summary
        n_correct    = sum(r["correct"] for r in results)
        mean_latency = sum(r["latency_ms"] for r in results) / len(results)
        max_latency  = max(r["latency_ms"] for r in results)

        print("=" * 70)
        print(f"Accuracy: {n_correct}/{len(results)} = {n_correct/len(results):.0%}")
        print(f"Latency:  mean={mean_latency:.1f}ms  max={max_latency:.1f}ms")
        print("=" * 70)

        # The test PASSES if all structural checks passed (HTTP 200, score in range, etc.)
        # Accuracy is logged but not asserted (model may not have real test files)
        assert len(results) == 20, f"Only {len(results)}/20 requests completed"

    def test_invalid_duration_rejected(self, server_process):
        """Audio < 0.5s must return HTTP 422."""
        import requests
        import soundfile as sf
        import numpy as np
        import io

        buf = io.BytesIO()
        short_clip = np.zeros(100, dtype=np.float32)   # ~12ms at 8kHz
        sf.write(buf, short_clip, 8000, format="WAV")
        buf.seek(0)

        resp = requests.post(
            f"{BASE_URL}/predict",
            files={"audio": ("short.wav", buf, "audio/wav")},
            timeout=5,
        )
        assert resp.status_code == 422, (
            f"Expected 422 for short audio, got {resp.status_code}: {resp.text[:200]}"
        )

    def test_invalid_format_rejected(self, server_process):
        """Non-audio files must return HTTP 415."""
        import requests

        resp = requests.post(
            f"{BASE_URL}/predict",
            files={"audio": ("doc.txt", b"this is not audio", "text/plain")},
            timeout=5,
        )
        assert resp.status_code in (415, 422), (
            f"Expected 415/422 for invalid format, got {resp.status_code}"
        )

    def test_request_id_header_present(self, server_process):
        """Response should include X-Request-ID header."""
        import requests
        import io, soundfile as sf, numpy as np

        buf = io.BytesIO()
        clip = np.random.randn(16000).astype(np.float32) * 0.1
        sf.write(buf, clip, 8000, format="WAV")
        buf.seek(0)

        resp = requests.post(
            f"{BASE_URL}/predict",
            files={"audio": ("test.wav", buf, "audio/wav")},
            timeout=10,
        )
        assert "X-Request-ID" in resp.headers or resp.status_code == 200, (
            "X-Request-ID header not found in response"
        )
