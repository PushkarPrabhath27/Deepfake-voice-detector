# Changelog

All notable milestones in this repository are documented below.

## [2.0.0] — IEEE NETCRYPT 2026 Release

### Added
- `W2VDeepfakeDetectorV2` frozen `microsoft/wavlm-base-plus` architecture (`~214K` trainable params, 12-layer softmax weighted sum, single-query attention pooling, 3-layer MLP).
- Five-seed ASVspoof 2019 LA evaluation (`1.03% ± 0.28%` EER, `0.0039 ± 0.0010` minDCF, `0.9990 ± 0.0004` AUC).
- Zero-shot cross-dataset evaluation on ASVspoof 2021 LA (`148,176` utterances, `6.40%` EER, `0.0247` minDCF).
- CPU efficiency benchmark (`26.81 GFLOPs`, `340 ms` latency per 4 s clip, `RTF = 0.085` / `11.8×` real-time).
- Complete paper LaTeX sources (`paper/main.tex`, `paper/references.bib`) and automated verification scripts (`scripts/b1_*`–`scripts/b8_*`).
- GitHub release documentation (`docs/ARCHITECTURE.md`, `docs/EXPERIMENTS.md`, `docs/DEPLOYMENT.md`, `docs/REPRODUCIBILITY.md`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, CI workflow).

## [1.1.0] — Single-Pass Wav2Vec2 Inference (Phase 11–14)

### Added
- `W2VDeepfakeDetector` (`facebook/wav2vec2-base`) achieving `1.42% ± 0.43%` EER on ASVspoof 2019 LA.
- Updated `DeepFakeInference` (`src/deployment/inference.py`) and FastAPI server (`src/deployment/fastapi_server.py`) v3.0.0 with Prometheus `/metrics`, `/health`, `/version`, `/detect`, and `/predict`.

## [1.0.0] — CIA-FG Multi-Spectrogram Telephony System (Phases 1–10)

### Added
- 8 kHz telephony channel simulator covering `G.711 μ-law`, `G.711 A-law`, `AMR-NB`, `Opus`, and `GSM-FR` with SNR/reverb/packet-loss augmentation.
- Mel, CQT, and Phase + Group Delay extractors with Pre-Norm Transformer and Conformer branches, codec identity classifier, MC Dropout uncertainty fusion (`AdaptiveFusionLayer`), EWC continual learning, and `DecisionEngine`.
- Empirical validation across 10 experimental phases establishing the `10.48%` EER spectrogram ceiling (`Results/phase1outputs/`–`Results/phase8outputs/`).
