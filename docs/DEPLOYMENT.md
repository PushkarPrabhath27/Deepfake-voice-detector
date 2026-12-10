# Deployment Guide

This repository ships a production FastAPI inference service, a policy-driven decision engine, an interactive Streamlit demo, and a Docker Compose stack with Redis, Prometheus, and Grafana.

---

## 1. FastAPI Service (`src/deployment/fastapi_server.py`)

### Environment Variables

Copy `.env.example` to `.env` and set required runtime variables:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `models/w2v_best.pt` | Path to trained checkpoint (`.pt`) |
| `THRESHOLD` | `0.5` | Classification score threshold (`FAKE` if `score >= threshold`) |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis endpoint for Compose stack |

### Running Locally

```bash
pip install -r requirements_inference.txt
export MODEL_PATH=models/w2v_best.pt
uvicorn src.deployment.fastapi_server:app --host 0.0.0.0 --port 8000
```

Or run directly via `__main__`:

```bash
python src/deployment/fastapi_server.py --host 0.0.0.0 --port 8000 --model models/w2v_best.pt
```

### API Endpoints

- `GET /` — Service metadata and route summary
- `GET /health` — Model load status, SHA-256 model hash prefix, uptime, compute device, and host memory stats
- `GET /version` — API version (`3.0.0`), model hash, and audio duration bounds (`0.5s – 60.0s`)
- `GET /metrics` — Prometheus counter (`requests_total`, `errors_total`) and latency histogram (`request_duration_seconds`)
- `POST /detect` & `POST /predict` — Multipart upload accepting `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`:

```json
{
  "request_id": "3c7b...",
  "label": "FAKE",
  "decision": "FAKE",
  "score": 0.9412,
  "confidence": "HIGH",
  "threshold_used": 0.5,
  "mode": "Phase11_Wav2Vec2_SinglePass",
  "time_ms": 182.4,
  "file_name": "sample.wav"
}
```

Every response includes an `X-Request-ID` header for log correlation. Uploaded temporary files are immediately deleted inside a `finally` block after inference.

---

## 2. Decision Engine & Privacy Controls

- **Risk Tiering ([`src/deployment/decision_engine.py`](../src/deployment/decision_engine.py)):** Separates model probability from call-center policy (`ALLOW`, `FLAG_FOR_REVIEW`, `BLOCK`, `AUTO_BLOCK`), forcing human review whenever confidence falls below threshold.
- **Privacy Pipeline ([`src/preprocessing/privacy_pipeline.py`](../src/preprocessing/privacy_pipeline.py)) & [`configs/deployment_config.yaml`](../configs/deployment_config.yaml):** Raw audio and spectrograms are never persisted (`log_raw_audio: false`, `log_spectrograms: false`).

---

## 3. Docker Compose Stack

[`docker-compose.yml`](../docker-compose.yml) provisions four services:

| Service | Port | Purpose |
|---|---:|---|
| `api` | `8000` | FastAPI inference service (4 GB memory limit, mounts `./models/final` and `./configs` read-only) |
| `redis` | `6379` | Redis 7 Alpine (`256 MB` LRU) |
| `prometheus` | `9090` | Scrapes `api:8000/metrics` every 15s via [`docker/prometheus.yml`](../docker/prometheus.yml) |
| `grafana` | `3000` | Pre-configured with Prometheus datasource in [`docker/grafana/datasources/prometheus.yml`](../docker/grafana/datasources/prometheus.yml) |

```bash
docker compose up --build -d
curl http://localhost:8000/health
```

> **Security note:** Change the default `GF_SECURITY_ADMIN_PASSWORD` in [`docker-compose.yml`](../docker-compose.yml) (or override via environment) before exposing Grafana beyond localhost.

---

## 4. Streamlit Demo

```bash
streamlit run scripts/demo.py
```

Note: `scripts/demo.py` targets the earlier `CIA-FG` `DeepFakeDetector` checkpoint (`checkpoints/best_model.pt`). When no checkpoint is present, it runs in demo mode with uninitialized weights and displays a sidebar warning.
