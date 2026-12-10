# Architecture Overview

This repository captures the complete engineering and research trajectory across two architectures:

1. **`W2VDeepfakeDetectorV2` (Phases 13–15, IEEE NETCRYPT 2026 Champion)** — Frozen self-supervised waveform representations (`WavLM-base-plus`) with learned layer-wise aggregation and single-query attention pooling.
2. **`CIA-FG` (Phases 1–10, Telephony Baseline)** — Multi-view spectrogram Transformer/Conformer ensemble with codec-identity adaptive gating, MC Dropout uncertainty modulation, and EWC continual learning.

---

## 1. W2VDeepfakeDetectorV2 (Frozen SSL Architecture)

Implemented in [`notebooks/phase15_cell1_arch.py`](../notebooks/phase15_cell1_arch.py) (with the Phase 11 Wav2Vec2 precursor in [`src/models/wav2vec_model.py`](../src/models/wav2vec_model.py)).

<div align="center">
  <img src="figures/architecture.png" alt="W2VDeepfakeDetectorV2 Architecture" width="60%" />
</div>

### Design Rationale

- **Why freeze the backbone?** Fine-tuning all ~95M SSL parameters on 25,380 ASVspoof 2019 training utterances overfits to the six training vocoders (`A01–A06`) and degrades out-of-domain generalization (unfreezing increased EER from `1.03%` to `1.63%` in our ablation).
- **Why multi-layer weighted sum?** Different transformer depths encode different acoustic properties. Learning a softmax-normalized weight vector $w \in \mathbb{R}^{12}$ over all 12 hidden states exposes where spoofing artifacts live without updating the backbone.
- **Why WavLM over Wav2Vec2?** `microsoft/wavlm-base-plus` is pre-trained with masked speech denoising over overlapping speakers, preserving fine-grained waveform anomaly sensitivity (`1.03%` vs. `1.42%` EER).

### Layer-by-Layer Specification

| Stage | Tensor Shape | Trainable Params | Details |
|---|---|---:|---|
| Input Waveform | `[B, 64000]` | 0 | 16 kHz mono, 4.0 s window (random crop train, center crop eval), `Wav2Vec2FeatureExtractor` zero-mean/unit-variance norm |
| SSL Encoder | `12 × [B, T, 768]` | 0 (`89.6M` frozen) | `microsoft/wavlm-base-plus`, `requires_grad=False`, `output_hidden_states=True` |
| Weighted Sum | `[B, T, 768]` | 12 | `softmax(layer_weights)` across transformer layers 1–12 |
| Attention Pooling | `[B, 768]` | 769 | Single learned query `nn.Linear(768, 1)` + temporal softmax |
| 3-Layer MLP | `[B, 1]` | ~213K | `768 → 256 → 64 → 1` with `GELU` and `Dropout(0.1)` |
| **Total** | — | **~214K** | **`420×` fewer trainable parameters** than full fine-tuning; `26.81 GFLOPs` / 4 s clip |

### Loss & Imbalance Handling

ASVspoof 2019 LA training is skewed (`2,580` bona fide vs. `22,800` spoofed). Training uses `BCEWithLogitsLoss` weighted by:

$$w_{\text{pos}} = \frac{N_{\text{bonafide}}}{N_{\text{spoof}}} = \frac{2580}{22800} \approx 0.113$$

where `y = 1` denotes the majority spoof class, downweighting per-sample majority gradient contribution equivalently to upweighting bona fide utterances.

---

## 2. Phase 11 Single-Pass `W2VDeepfakeDetector`

Implemented in [`src/models/wav2vec_model.py`](../src/models/wav2vec_model.py) and served by [`src/deployment/inference.py`](../src/deployment/inference.py) and [`src/deployment/fastapi_server.py`](../src/deployment/fastapi_server.py):

- Frozen `facebook/wav2vec2-base` encoder (`last_hidden_state` mean-pooled across time).
- Trainable 3-layer MLP (`768 → 256 → 64 → 1`, `GELU`, `Dropout(0.1)`).
- Serves as the production FastAPI inference engine (`DeepFakeInference`) with automatic resampling to 16 kHz and `soundfile` fallback for `.flac` files.

---

## 3. CIA-FG Multi-Spectrogram Telephony Stack (Phases 1–10)

Implemented modularly under `src/`:

| Module | Files | Responsibility |
|---|---|---|
| **Preprocessing** | [`src/preprocessing/phone_channel_simulator.py`](../src/preprocessing/phone_channel_simulator.py), [`codec_augmentor.py`](../src/preprocessing/codec_augmentor.py), [`audio_loader.py`](../src/preprocessing/audio_loader.py) | 8 kHz telephony channel simulation across 5 codecs (`G.711 μ-law`, `G.711 A-law`, `AMR-NB`, `Opus`, `GSM-FR`), SNR `10–30 dB`, reverb `RT60 0.1–0.5s`, packet loss `5–15%` |
| **Privacy** | [`src/preprocessing/privacy_pipeline.py`](../src/preprocessing/privacy_pipeline.py) | Ensures raw audio is not persisted to disk; hashes speaker identifiers and enforces retention policies |
| **Features** | [`src/features/mel_extractor.py`](../src/features/mel_extractor.py), [`cqt_extractor.py`](../src/features/cqt_extractor.py), [`phase_extractor.py`](../src/features/phase_extractor.py), [`multi_spectrogram.py`](../src/features/multi_spectrogram.py) | Extracts aligned Mel `[128, 201]`, CQT `[84, 201]`, and Phase + Group Delay `[2, 257, 201]` tensors |
| **Branches** | [`src/models/transformer_branch.py`](../src/models/transformer_branch.py), [`conformer.py`](../src/models/conformer.py), [`patch_embedding.py`](../src/models/patch_embedding.py) | 4-layer Pre-Norm Transformer (`d_model=256`, `nhead=8`) and Conformer branch variants |
| **Fusion & Uncertainty** | [`src/models/codec_classifier.py`](../src/models/codec_classifier.py), [`adaptive_fusion.py`](../src/models/adaptive_fusion.py), [`uncertainty_estimator.py`](../src/models/uncertainty_estimator.py), [`full_model.py`](../src/models/full_model.py) | Inverse-variance MC Dropout weighting (`T=30` passes) modulated by codec gate weights |
| **Training** | [`src/training/losses.py`](../src/training/losses.py), [`continual_learner.py`](../src/training/continual_learner.py), [`trainer.py`](../src/training/trainer.py) | Focal Loss, Supervised Contrastive Loss (`SupConLoss`), and Elastic Weight Consolidation (EWC, `λ=1000`) |
| **Decision & Serving** | [`src/deployment/decision_engine.py`](../src/deployment/decision_engine.py), [`onnx_exporter.py`](../src/deployment/onnx_exporter.py), [`fastapi_server.py`](../src/deployment/fastapi_server.py) | Risk tiering (`ALLOW` / `FLAG` / `BLOCK` / `AUTO_BLOCK`), confidence gating, ONNX export, Prometheus metrics |

### Why CIA-FG Motivated the Pivot to Frozen SSL

Empirically, all spectrogram-based branches suffered two fundamental bottlenecks verified in `Results/`:
1. **Codec gate collapse (Phase 3):** The learned codec classifier produced virtually identical branch weights across all five codecs (`Mel=0.256`, `CQT=0.416`, `Phase=0.328`), failing to specialize per channel.
2. **Spectral information floor (Phases 7–8):** Even after adding Conformer layers, `FocalLoss + SupConLoss`, temperature scaling (`T=0.6095`), and isotonic calibration, spectrogram frontends plateaued at **10.48% EER**. Moving to raw-waveform frozen SSL immediately lowered EER to **1.42%** (Wav2Vec2) and **1.03%** (WavLM).
