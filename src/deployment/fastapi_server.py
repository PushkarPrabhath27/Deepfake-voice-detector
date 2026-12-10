"""
Task 5.2 — Hardened CIA-FG FastAPI Server (Phase 11)
====================================================
Upgraded to use the new robust Wav2Vec2 Phase 11 Inference Engine.
- Removes the old Phase 5/8 Oracle and Calibration parameters since Wav2Vec2 
  inherently generalizes without explicit threshold routing.

Usage:
    python src/deployment/fastapi_server.py --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.deployment.inference import DeepFakeInference

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Prometheus (optional) ─────────────────────────────────────────────────────
try:
    from prometheus_client import (
        Counter, Histogram, CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST,
    )
    _PROM_REGISTRY    = CollectorRegistry()
    _COUNTER_TOTAL    = Counter("requests_total",    "Total requests",
                                ["endpoint", "status"], registry=_PROM_REGISTRY)
    _COUNTER_ERRORS   = Counter("errors_total",      "Total errors",
                                ["endpoint"],         registry=_PROM_REGISTRY)
    _HIST_LATENCY     = Histogram(
        "request_duration_seconds", "Request latency",
        ["endpoint"],
        buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
        registry=_PROM_REGISTRY,
    )
    PROMETHEUS_ENABLED = True
    logger.info("Prometheus metrics enabled")
except ImportError:
    PROMETHEUS_ENABLED = False
    logger.warning("prometheus_client not installed — /metrics will return stub response")

# ── Constants ──────────────────────────────────────────────────────────────────
MIN_DURATION_S   = 0.5
MAX_DURATION_S   = 60.0
ALLOWED_FORMATS  = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# ── Response Models ────────────────────────────────────────────────────────────

class DetectResponse(BaseModel):
    """Detection response with pipeline outputs."""
    request_id:       str
    label:            str        # "REAL" or "FAKE"
    decision:         str        # alias
    score:            float
    confidence:       str
    threshold_used:   float
    mode:             str
    time_ms:          float
    file_name:        str


class HealthResponse(BaseModel):
    """Server health and model metadata."""
    status:            str
    model_version:     str
    uptime_s:          float
    device:            str
    memory_used_mb:    float
    memory_total_mb:   float


# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "CIA-FG DeepFake Voice Detector API",
    description = (
        "Detects AI-synthesized (deepfake) voice audio over telephone codecs.\n\n"
        "**Phase 11**: Upgraded to use state-of-the-art Wav2Vec2 representations."
    ),
    version = "3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins =["*"],
    allow_methods =["*"],
    allow_headers =["*"],
)

# ── Global State ──────────────────────────────────────────────────────────────
engine: Optional[DeepFakeInference] = None
_start_time    = time.time()
_model_hash    = "unknown"

def _sha256_file(path: str) -> str:
    """Compute SHA-256 hex digest of a file for artifact versioning."""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:12]
    except OSError:
        return "unavailable"

def _memory_stats() -> tuple[float, float]:
    """Return (used_mb, total_mb) system memory."""
    try:
        import psutil
        vm    = psutil.virtual_memory()
        used  = vm.used  / 1e6
        total = vm.total / 1e6
        return used, total
    except ImportError:
        return 0.0, 0.0


@app.on_event("startup")
async def startup_event() -> None:
    """Load inference engine at server startup."""
    global engine, _model_hash

    model_path = os.environ.get(
        "MODEL_PATH",
        str(Path(__file__).resolve().parents[2] / "models" / "w2v_best.pt"),
    )

    if not Path(model_path).exists():
        logger.error(f"Wav2Vec2 Model not found at {model_path}. /detect will fail.")
        return

    logger.info(f"Loading CIA-FG model: {model_path}")
    engine = DeepFakeInference(
        model_path = model_path,
        threshold = float(os.environ.get("THRESHOLD", "0.5"))
    )

    _model_hash = _sha256_file(model_path)
    logger.info(f"Server ready | model={_model_hash}")


# ── Middleware: X-Request-ID ───────────────────────────────────────────────────

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Inject a UUID X-Request-ID header on every response."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# ── Helpers ───────────────────────────────────────────────────────────────────

def _validate_audio_duration(file_bytes: bytes, suffix: str) -> float:
    try:
        import soundfile as sf
        with sf.SoundFile(io.BytesIO(file_bytes)) as f:
            duration = len(f) / f.samplerate
    except Exception:
        try:
            import librosa
            y, sr = librosa.load(io.BytesIO(file_bytes), sr=None, mono=True)
            duration = len(y) / sr
        except Exception as ex:
            raise HTTPException(
                status_code=422,
                detail=f"Cannot read audio file: {ex}"
            ) from ex

    if duration < MIN_DURATION_S:
        raise HTTPException(
            status_code=422,
            detail=f"Audio too short: {duration:.2f}s (minimum {MIN_DURATION_S}s)."
        )
    if duration > MAX_DURATION_S:
        raise HTTPException(
            status_code=422,
            detail=f"Audio too long: {duration:.2f}s (maximum {MAX_DURATION_S}s)."
        )
    return duration


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Status"])
async def health() -> HealthResponse:
    used_mb, total_mb = _memory_stats()
    return HealthResponse(
        status          = "ok" if engine is not None else "no_model",
        model_version   = _model_hash,
        uptime_s        = round(time.time() - _start_time, 1),
        device          = str(engine.device) if engine else "N/A",
        memory_used_mb  = round(used_mb,  1),
        memory_total_mb = round(total_mb, 1),
    )


@app.get("/version", tags=["Status"])
async def version() -> dict:
    return {
        "api_version":    "3.0.0",
        "model_hash":     _model_hash,
        "min_duration_s": MIN_DURATION_S,
        "max_duration_s": MAX_DURATION_S,
    }


@app.get("/metrics", tags=["Observability"])
async def metrics() -> PlainTextResponse:
    if not PROMETHEUS_ENABLED:
        return PlainTextResponse("# prometheus_client not installed\n", media_type="text/plain")
    return PlainTextResponse(generate_latest(_PROM_REGISTRY).decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


async def _run_inference(file: UploadFile, request: Request, endpoint_name: str) -> DetectResponse:
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    t0         = time.perf_counter()

    if engine is None:
        if PROMETHEUS_ENABLED: _COUNTER_ERRORS.labels(endpoint=endpoint_name).inc()
        raise HTTPException(status_code=503, detail="Model not loaded. Check MODEL_PATH.")

    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in ALLOWED_FORMATS:
        if PROMETHEUS_ENABLED: _COUNTER_ERRORS.labels(endpoint=endpoint_name).inc()
        raise HTTPException(status_code=415, detail=f"Unsupported format: '{suffix}'")

    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to read upload: {exc}") from exc

    _validate_audio_duration(file_bytes, suffix)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        result = engine.predict(tmp_path)

    except ValueError as exc:
        if PROMETHEUS_ENABLED: _COUNTER_ERRORS.labels(endpoint=endpoint_name).inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        if PROMETHEUS_ENABLED: _COUNTER_ERRORS.labels(endpoint=endpoint_name).inc()
        logger.exception("Inference runtime error")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
    finally:
        if tmp_path:
            try: os.unlink(tmp_path)
            except OSError: pass

    latency_ms = (time.perf_counter() - t0) * 1000

    if PROMETHEUS_ENABLED:
        _COUNTER_TOTAL.labels(endpoint=endpoint_name, status="200").inc()
        _HIST_LATENCY.labels(endpoint=endpoint_name).observe(latency_ms / 1000.0)

    logger.info(
        f"[{request_id[:8]}] {endpoint_name}: "
        f"decision={result.get('label')} score={result.get('score', 0):.4f} "
        f"latency={latency_ms:.1f}ms"
    )

    return DetectResponse(
        request_id         = request_id,
        label              = result.get("label", "UNKNOWN"),
        decision           = result.get("label", "UNKNOWN"),
        score              = float(result.get("score", 0.0)),
        confidence         = result.get("confidence", "LOW"),
        threshold_used     = float(result.get("threshold_used", 0.5)),
        mode               = result.get("mode", "unknown"),
        time_ms            = round(latency_ms, 1),
        file_name          = file.filename or "unknown",
    )


@app.post("/detect", response_model=DetectResponse, tags=["Detection"])
async def detect(request: Request, file: UploadFile = File(...)) -> DetectResponse:
    return await _run_inference(file, request, "detect")

@app.post("/predict", response_model=DetectResponse, tags=["Detection"])
async def predict(request: Request, file: UploadFile = File(...)) -> DetectResponse:
    return await _run_inference(file, request, "predict")

@app.get("/", tags=["Status"])
async def root() -> dict:
    return {
        "service":  "CIA-FG DeepFake Voice Detector",
        "version":  "3.0.0",
        "docs":     "/docs",
        "health":   "GET /health",
        "detect":   "POST /detect",
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CIA-FG DeepFake Detector API Server")
    parser.add_argument("--host",   default="0.0.0.0",            help="Bind host")
    parser.add_argument("--port",   default=8000, type=int,        help="Bind port")
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", "models/w2v_best.pt"),
        help="Path to trained model checkpoint",
    )
    parser.add_argument("--reload", action="store_true",            help="Auto-reload")
    args = parser.parse_args()

    os.environ.setdefault("MODEL_PATH", args.model)
    uvicorn.run(
        "src.deployment.fastapi_server:app",
        host      = args.host,
        port      = args.port,
        log_level = "info",
        reload    = args.reload,
    )
