# Security Policy

## Supported Versions

| Version | Supported | Notes |
|---|---|---|
| `2.0.x` | Yes | Frozen SSL (`W2VDeepfakeDetectorV2`) + Phase 11 FastAPI server |
| `1.0.x` | Security fixes only | CIA-FG multi-spectrogram telephony stack |

## Reporting a Vulnerability

If you discover a security vulnerability (for example, path traversal in audio uploads, denial-of-service on malformed audio files, or secret leakage), **please do not open a public issue**.

Use GitHub's private vulnerability reporting feature (**Security → Advisories → Report a vulnerability**) on this repository, and include:

1. Affected file(s) and endpoint(s)
2. Minimal reproduction steps or payload
3. Potential impact and suggested mitigation

You can expect an initial acknowledgment within 72 hours.

## Security & Privacy Design Notes

- **No raw audio persistence:** [`src/deployment/fastapi_server.py`](src/deployment/fastapi_server.py) processes uploads via temporary files deleted in a `finally` block; [`configs/deployment_config.yaml`](configs/deployment_config.yaml) enforces `log_raw_audio: false` and `log_spectrograms: false`.
- **Upload bounds:** FastAPI validates extensions (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`) and duration bounds (`0.5s – 60.0s`) before running inference.
- **Secrets management:** Never commit `.env` files, Hugging Face tokens, W&B keys, or Groq keys. Use [`.env.example`](.env.example) as a template.
- **Docker Compose defaults:** Change `GF_SECURITY_ADMIN_PASSWORD` in [`docker-compose.yml`](docker-compose.yml) before exposing Grafana beyond localhost.
