# DeepFake Voice Detector

**Zero-shot speech anti-spoofing with frozen self-supervised representations (`W2VDeepfakeDetectorV2`) and telephony robustness benchmarks.**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![IEEE NETCRYPT 2026](https://img.shields.io/badge/IEEE%20NETCRYPT%202026-Accepted%20(Pending%20Publication)-00629B?logo=ieee&logoColor=white)](#publication)

---

## Publication

This repository contains the source code, experiment logs, paper LaTeX sources, and evaluation artifacts for:

> **Zero-Shot Deepfake Voice Detection via Frozen Self-Supervised Representations: A Lightweight Edge-Deployable Architecture**  
> Pushkar Prabhath R, V Sonika Reddy, Sai Nithya Miryala, Bidyapathi Thiyam  
> Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham  
> **Venue:** IEEE NETCRYPT 2026 (School of Computer and Systems Sciences, JNU, New Delhi) — Paper ID: `833`  
> **Status:** Accepted *(IEEE Xplore URL and DOI will be added once published)*

---

## Why This Project Exists

Voice anti-spoofing models routinely fail when evaluated against synthesis algorithms unseen during training. On **ASVspoof 2019 Logical Access (LA)**, systems train on six known attacks (`A01–A06`) and are tested against thirteen attacks (`A07–A19`), eleven of which are completely unseen.

Over ten experimental phases (`Phases 1–10`), we evaluated a multi-spectrogram telephony ensemble (**CIA-FG**: Mel, CQT, and Phase + Group Delay Transformer branches with codec-informed gating, Conformer layers, supervised contrastive loss, and temperature scaling). Across ten frontend and calibration variants, spectrogram-based models hit an empirical **10.48% EER ceiling** because short-time spectral transforms discard sub-frame phase and micro-temporal discontinuities introduced by neural vocoders.

Switching to raw-waveform representations from a **completely frozen** self-supervised speech encoder (`microsoft/wavlm-base-plus`) broke through that ceiling:

| Highlight | Measured Value | Context |
|---|---|---|
| **ASVspoof 2019 LA EER** | **1.03% ± 0.28%** | 5-seed mean (`0.8961%` on seed 42; `0.9990 ± 0.0004` AUC) |
| **ASVspoof 2019 LA minDCF** | **0.0039 ± 0.0010** | Operating prior `p_target = 0.05` |
| **ASVspoof 2021 LA EER** | **6.40%** (`0.0247` minDCF) | Zero-shot transfer across **148,176** utterances, no retraining |
| **Trainable Parameters** | **214K** (`420×` reduction) | `89.6M` encoder weights remain frozen (`~89.86M` total) |
| **CPU Inference Latency** | **340 ms / 4s clip** | Single-threaded Intel i7-11800H (`26.81 GFLOPs`, **11.8× real-time**, RTF `0.085`) |

---

## Architecture (`W2VDeepfakeDetectorV2`)

Freezing the SSL backbone prevents catastrophic forgetting of natural speech priors while restricting optimization to a compact 214K-parameter classification head ([`notebooks/phase15_cell1_arch.py`](notebooks/phase15_cell1_arch.py), [`paper/main.tex`](paper/main.tex)).

```text
Raw Waveform (16 kHz, 4s / 64,000 samples, Wav2Vec2FeatureExtractor norm)
   │
   ▼
Frozen WavLM-base-plus Encoder (12 Transformer Layers, 89.6M frozen params)
   │   └─ extracts hidden states h_1 ... h_12, each [B, T, 768]
   ▼
Learned Layer-Wise Weighted Sum: h_w = Σ softmax(w)_i · h_i    (w ∈ ℝ¹²)
   │
   ▼
Single-Query Attention Pooling:  α = softmax(w_aᵀ h_t), z = Σ α_t h_t ∈ ℝ⁷⁶⁸
   │
   ▼
3-Layer MLP Classifier: 768 → 256 → 64 → 1  (GELU, Dropout 0.1)
   │
   ▼
Binary Logit (Bona fide vs. Spoof; class-imbalance weight w_pos = 2580 / 22800 ≈ 0.113)
```

For architectural history covering both the Phase 11 single-pass `Wav2Vec2` model ([`src/models/wav2vec_model.py`](src/models/wav2vec_model.py)) and the Phases 1–10 `CIA-FG` multi-spectrogram telephony stack ([`src/models/full_model.py`](src/models/full_model.py)), see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Benchmark Results

### 1. Comparison on ASVspoof 2019 LA and 2021 LA

All `2019 LA` metrics for our frozen SSL models are 5-seed means ± standard deviation from [`Results/phase15outputs/paper_numbers.json`](Results/phase15outputs/paper_numbers.json) and [`Results/phase15outputs/cross_dataset_results.json`](Results/phase15outputs/cross_dataset_results.json).

| System | ASVspoof 2019 EER (%) ↓ | minDCF (0.05) ↓ | ASVspoof 2021 EER (%) ↓ | Trainable Params |
|---|---:|---:|---:|---:|
| LFCC-GMM (Baseline) | 8.09 | 0.2116 | — | Classical |
| CQCC-GMM (Baseline) | 9.57 | 0.2366 | — | Classical |
| RawNet2 | 5.31 | 0.1213 | — | ~25M |
| AASIST | 0.83 | 0.0275 | ~7.7 (lit. est.) | ~297K |
| Fine-tuned Wav2Vec2 | ~3.80 | ~0.09 | — | ~94.7M |
| Frozen `Wav2Vec2-base` (Ours, Phase 14) | 1.42 ± 0.43 | — | — | 214K |
| **Frozen `WavLM-base-plus` (Ours, Phase 15)** | **1.03 ± 0.28** | **0.0039 ± 0.0010** | **6.40** | **214K** |

> **Why WavLM outperforms Wav2Vec2:** Unlike Wav2Vec2 (contrastive predictive coding on clean speech), WavLM is pre-trained with a denoising objective over overlapping speech, making its lower-layer representations more sensitive to subtle waveform discontinuities from neural vocoders.

### 2. Layer Importance, Latent Space, Training Dynamics & Ablations

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig1_layer_weights_wavlm.png" alt="WavLM Layer Weights" width="100%" />
      <p><strong>Figure 1 — Learned Layer Weights:</strong> Lower acoustic layers (<code>L1–L4</code>) carry <strong>58.2%</strong> of the total softmax weight (peaking at <code>L3 = 0.210</code>), compared to 23.0% for phonemic (<code>L5–L8</code>) and 18.8% for semantic layers (<code>L9–L12</code>).</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig2_tsne_wavlm.png" alt="WavLM Frozen Latent Space t-SNE" width="100%" />
      <p><strong>Figure 2 — Frozen Latent Space (t-SNE):</strong> Bona fide speech forms a compact cluster separated from unseen attacks (<code>A07–A19</code>) without fine-tuning the backbone. Griffin-Lim attacks sit furthest away; WaveRNN/WaveGlow sit closer.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig3_training_curve.png" alt="Training Dynamics" width="100%" />
      <p><strong>Figure 3 — Training Convergence (Seed 42):</strong> Weighted BCE loss plateaus around epochs 6–7 under AdamW (<code>lr=1e-3</code>, cosine annealing, batch size 16) within a 10-epoch CPU budget.</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig4_ablation.png" alt="Architecture Ablations" width="100%" />
      <p><strong>Figure 4 — Architecture Ablation:</strong> Unfreezing the encoder raises EER from <strong>1.03%</strong> to <strong>1.63%</strong> (catastrophic forgetting). A 3-layer MLP beats both 1-layer (<strong>2.96%</strong>) and 5-layer (<strong>1.14%</strong>) heads.</p>
    </td>
  </tr>
</table>

### 3. Per-Attack Breakdown on ASVspoof 2019 LA (`A07–A19`)

Results from [`Results/phase15outputs/per_attack_wavlm.json`](Results/phase15outputs/per_attack_wavlm.json):

| Attack | Vocoder / Synthesis Family | Spoof Utterances | EER (%) ↓ | minDCF ↓ | AUC ↑ |
|---|---|---:|---:|---:|---:|
| `A07` | Griffin-Lim (vocoder-free) | 2,489 | 0.40 | 0.0021 | 0.9998 |
| `A08` | WaveNet vocoder | 2,544 | 1.64 | 0.0062 | 0.9922 |
| `A09` | Griffin-Lim (vocoder-free) | 2,502 | 0.03 | 0.0001 | 1.0000 |
| `A10` | WaveRNN vocoder | 2,531 | 2.30 | 0.0105 | 0.9846 |
| `A11` | Griffin-Lim (vocoder-free) | 2,576 | 0.19 | 0.0009 | 1.0000 |
| `A12` | WaveNet vocoder | 2,500 | 0.19 | 0.0011 | 1.0000 |
| `A13` | Griffin-Lim (vocoder-free) | 2,502 | 0.00 | 0.0000 | 1.0000 |
| `A14` | WaveGlow vocoder | 2,517 | 0.35 | 0.0014 | 0.9999 |
| `A15` | WaveRNN vocoder | 2,542 | 0.91 | 0.0058 | 0.9984 |
| `A16` | Waveform concatenation | 2,488 | 0.19 | 0.0009 | 0.9999 |
| `A17` | Neural vocoder (hybrid) | 2,483 | 0.95 | 0.0038 | 0.9986 |
| `A18` | Waveform filtering | 2,571 | 1.18 | 0.0059 | 0.9970 |
| `A19` | WaveRNN vocoder | 2,528 | 0.41 | 0.0013 | 0.9995 |

### 4. Telephony Codec & Spectrogram Baseline Studies (Phases 1–10)

Before pivoting to frozen SSL, we benchmarked multi-view spectrograms across five telephone codecs (`G.711 μ-law`, `G.711 A-law`, `AMR-NB`, `GSM-FR`, `Opus`), channel SNR/packet-loss grids, and probability calibration. Key diagnostic findings below; **every chart and JSON report across all 15 phases** is documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase1outputs/phase3outputs/gating_heatmap.png" alt="Learned Gating Weights Across Codecs" width="100%" />
      <p><strong>Phase 3 Gating Diagnostic:</strong> Softmax gate weights collapsed to uniform constants across codecs (<code>Mel=0.256</code>, <code>CQT=0.416</code>, <code>Phase=0.328</code>), prompting the Phase 5/8 codec-oracle and waveform investigations.</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase6outputs/phase6_degradation_heatmap.png" alt="SNR and Packet Loss Degradation Heatmap" width="100%" />
      <p><strong>Phase 6 Channel Degradation:</strong> EER degrades smoothly from <code>6.48%</code> (30 dB, 0% packet loss) to <code>11.67%</code> (10 dB, 15% packet loss) on simulated call-center channels.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase1outputs/phase3outputs/codec_eer.png" alt="Per-Codec EER Breakdown" width="100%" />
      <p><strong>Phase 3 Per-Codec EER:</strong> Consistent 7.39%–7.99% EER across all five telephony codecs (overall 7.69% in Phase 3; 10.48% after Phase 8 threshold calibration on resampled splits).</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase8outputs/calibration_curve.png" alt="Temperature Scaling Calibration Curve" width="100%" />
      <p><strong>Phase 8 Calibration:</strong> Temperature scaling (<code>T = 0.6095</code>) reduced Expected Calibration Error (ECE) from <code>0.073</code> to <code>0.052</code> (and down to <code>0.0466</code> on the final Phase 8 sweep).</p>
    </td>
  </tr>
</table>

---

## Repository Structure

```text
deepfake_voice_detector/
├── .github/
│   ├── ISSUE_TEMPLATE/             # Bug report and feature request templates
│   ├── workflows/ci.yml            # GitHub Actions CI (unit tests + lint checks)
│   └── pull_request_template.md
├── configs/
│   ├── base_config.yaml            # Audio, Mel/CQT/Phase, channel, and model constants
│   ├── training_config.yaml        # Training schedule, AdamW, SpecAugment, EWC params
│   └── deployment_config.yaml      # FastAPI, ONNX, Prometheus, Redis, privacy config
├── docker/
│   ├── prometheus.yml              # Scrape target for FastAPI /metrics
│   └── grafana/datasources/        # Grafana Prometheus datasource provisioning
├── docs/
│   ├── ARCHITECTURE.md             # W2VDeepfakeDetectorV2 & CIA-FG design details
│   ├── DEPLOYMENT.md               # FastAPI, Docker Compose, security & privacy controls
│   ├── EXPERIMENTS.md              # Full Phase 1–15 log with all charts and metrics
│   └── REPRODUCIBILITY.md          # Dataset setup, scripts, and paper compilation
├── notebooks/                      # Kaggle phase-by-phase training/eval notebooks & generators
├── paper/
│   ├── main.tex                    # IEEEtran paper source
│   ├── references.bib              # Verified BibTeX bibliography (20 references)
│   └── OUTLINE.md                  # Original CIA-FG paper design outline
├── Results/                        # Verified evaluation JSONs, CSV/TeX tables, and PNG/PDF figures
├── scripts/                        # Training, evaluation, figure generation, and paper checks
├── src/
│   ├── deployment/                 # FastAPI server, Phase 11 inference engine, decision engine, ONNX
│   ├── evaluation/                 # EER, minDCF, ROC-AUC, ECE, per-codec metrics, visualizers
│   ├── features/                   # Mel, CQT, Phase+GroupDelay, and codec feature extractors
│   ├── models/                     # W2VDeepfakeDetector, CIA-FG Transformer/Conformer, fusion, MC Dropout
│   ├── preprocessing/              # Audio loader, phone channel simulator, codec augmentor, privacy pipeline
│   └── training/                   # Dataset, Focal/SupCon losses, trainer, EWC continual learner
├── tests/
│   ├── adversarial/                # Codec robustness, fairness, replay attack, edge cases
│   ├── integration/                # API endpoint, EWC, and full pipeline tests
│   └── unit/                       # Fast unit tests for fusion, decision engine, metrics, branches
├── .env.example                    # Environment variable template (no real secrets)
├── CHANGELOG.md
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── docker-compose.yml
├── Dockerfile
├── LICENSE                         # MIT License
├── requirements.txt                # Full training + evaluation dependencies
├── requirements_inference.txt      # Lightweight serving dependencies
└── setup.py
```

> **Note on omitted artifacts:** Trained `.pt`/`.pkl` model checkpoints (up to 361 MB each), raw audio files, large multi-megabyte score dumps, and the upstream `ASVspoof2021` clone are excluded via [`.gitignore`](.gitignore). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) to download datasets and regenerate checkpoints.

---

## Quickstart

### 1. Install Dependencies

```bash
git clone https://github.com/PushkarPrabhath27/Deepfake-voice-detector.git
cd Deepfake-voice-detector

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Full training & development environment
pip install -r requirements.txt
pip install transformers>=4.35.0
pip install -e .

# Or lightweight serving-only dependencies
pip install -r requirements_inference.txt
```

System prerequisites: `ffmpeg` and `libsndfile` (used by `torchaudio`/`soundfile` and telephony codec simulation).

### 2. Run Unit Tests

```bash
# Core model, fusion, decision engine, and metrics tests (no external audio datasets required)
pytest tests/unit/test_adaptive_fusion.py tests/unit/test_decision_engine.py tests/unit/test_metrics.py tests/unit/test_transformer_branch.py -v

# Full unit suite (requires librosa installed)
pytest tests/unit/ -v
```

### 3. Run Inference (CLI or FastAPI Server)

Place a trained checkpoint at `models/w2v_best.pt` (or set `MODEL_PATH`):

```bash
# Single-file CLI inference
python src/deployment/inference.py path/to/audio.wav --model models/w2v_best.pt --device cpu

# Start FastAPI server (GET /health, GET /metrics, POST /detect, POST /predict)
export MODEL_PATH=models/w2v_best.pt
uvicorn src.deployment.fastapi_server:app --host 0.0.0.0 --port 8000
```

Or launch the full Docker Compose stack (API + Redis + Prometheus + Grafana):

```bash
docker compose up --build
```

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for endpoint schemas, Prometheus metrics, and privacy guarantees.

### 4. Reproduce Paper Experiments & Figures

1. Download **ASVspoof 2019 LA** (`LA.zip`, Edinburgh DataShare) and optionally **ASVspoof 2021 LA** (`asvspoof-challenge/2021` + audio archive) following [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
2. Run the Phase 15 training/evaluation cells in [`notebooks/phase15_cell1_arch.py`](notebooks/phase15_cell1_arch.py) and [`notebooks/gen_phase15_crossdataset.py`](notebooks/gen_phase15_crossdataset.py).
3. Regenerate paper figures, per-attack tables, and run the submission verification checklist:

```bash
python scripts/b3_generate_all_figures.py
python scripts/b8_final_checklist.py
```

---

## Documentation Index

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | `W2VDeepfakeDetectorV2` (WavLM), `W2VDeepfakeDetector` (Wav2Vec2), and CIA-FG architecture specs |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | Complete Phase 1–15 experimental progression and gallery of all evaluation figures |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | FastAPI endpoints, `DecisionEngine` policy tiers, Docker Compose, monitoring, privacy |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Dataset acquisition, Kaggle workflows, paper build instructions, benchmark hardware |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Coding standards, test coverage expectations, branch and PR workflow |
| [`SECURITY.md`](SECURITY.md) | Vulnerability reporting and security/privacy assumptions |
| [`CHANGELOG.md`](CHANGELOG.md) | Versioned history across Phases 1–15 |

---

## Citation

If you use this codebase or benchmark results in your research, please cite the IEEE NETCRYPT 2026 paper (DOI/URL will be updated upon IEEE Xplore publication):

```bibtex
@inproceedings{prabhath2026zeroshot,
  title     = {Zero-Shot Deepfake Voice Detection via Frozen Self-Supervised Representations: A Lightweight Edge-Deployable Architecture},
  author    = {Prabhath R, Pushkar and Reddy, V Sonika and Miryala, Sai Nithya and Thiyam, Bidyapathi},
  booktitle = {Proceedings of the IEEE International Conference on Network and Cryptology (NETCRYPT 2026)},
  year      = {2026},
  note      = {Accepted; IEEE Xplore publication link pending}
}
```

---

## License

Released under the [MIT License](LICENSE).
