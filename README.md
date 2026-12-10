<div align="center">

# Zero-Shot Deepfake Voice Detection

**Frozen Self-Supervised Representations (`W2VDeepfakeDetectorV2`) for Lightweight, Edge-Deployable Speech Anti-Spoofing**

[![CI](https://github.com/PushkarPrabhath27/Deepfake-voice-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/PushkarPrabhath27/Deepfake-voice-detector/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IEEE NETCRYPT 2026](https://img.shields.io/badge/IEEE%20NETCRYPT%202026-Accepted%20(Paper%20833)-00629B?logo=ieee&logoColor=white)](#publication)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Publication](#publication) · [The Zero-Shot Problem](#the-zero-shot-problem--the-1048-spectrogram-ceiling) · [Architecture](#architecture-w2vdeepfakedetectorv2) · [Benchmarks](#benchmark-results) · [Per-Attack & Ablations](#per-attack-vocoder-analysis-a07a19) · [Telephony Studies](#telephony-codec--spectrogram-studies-phases-110) · [Quickstart](#quickstart)

</div>

---

Voice anti-spoofing detectors trained on known Text-to-Speech (TTS) and Voice Conversion (VC) systems routinely collapse when evaluated against synthesis pipelines they have never seen. This repository contains the full codebase, 15-phase experimental logs, evaluation charts, deployment server, and LaTeX source for **`W2VDeepfakeDetectorV2`** — a zero-shot speech deepfake detector that keeps a pre-trained `WavLM-base-plus` encoder completely frozen (`89.6M` params) and trains only a **`214K`-parameter** classification head.

Across five independent seeds on **ASVspoof 2019 Logical Access (LA)** (trained only on `A01–A06`, evaluated on 13 attacks including 11 unseen vocoders `A07–A19`), the model reaches **`1.03% ± 0.28%` EER** and **`0.0039 ± 0.0010` minDCF**. Evaluated **zero-shot** with no retraining or domain adaptation on **ASVspoof 2021 LA** (`148,176` telephone/codec-degraded utterances), it achieves **`6.40%` EER** and **`0.0247` minDCF** — running on a single CPU thread in **`340 ms`** per 4-second clip (`11.8×` faster than real-time).

---

## Publication

| Field | Details |
|---|---|
| **Paper Title** | *Zero-Shot Deepfake Voice Detection via Frozen Self-Supervised Representations: A Lightweight Edge-Deployable Architecture* |
| **Authors** | Pushkar Prabhath R, V Sonika Reddy, Sai Nithya Miryala, Bidyapathi Thiyam — *Dept. of Computer Science and Engineering, Amrita Vishwa Vidyapeetham* |
| **Venue** | **4th IEEE International Conference on Networks and Cryptology (IEEE NETCRYPT 2026)** — School of Computer and Systems Sciences, JNU, New Delhi (`Paper ID: 833`) |
| **Status** | **Accepted** — *IEEE Xplore URL and DOI will be linked here once published* |
| **LaTeX Source** | [`paper/main.tex`](paper/main.tex) · [`paper/references.bib`](paper/references.bib) |

### Core Contributions

1. **Empirical Spectrogram Ceiling (`10.48%` EER):** Across ten experimental frontend and calibration phases (`Phases 1–10`) covering MFCC (13/26/39 coefficients), log-Mel (40/80 filter banks), CQCC, delta features, and multi-branch spectrogram transformers, we show that spectral frontends discard sub-frame phase and micro-temporal cues, imposing a best-observed `10.48%` EER floor on ASVspoof 2019 LA.
2. **Frozen SSL Architecture (`W2VDeepfakeDetectorV2`):** Combines a frozen `microsoft/wavlm-base-plus` backbone with a learned 12-layer softmax weighted sum, single-query attention pooling, and a 3-layer MLP (`214K` trainable parameters — a **`420×` reduction** vs. full ~95M SSL fine-tuning).
3. **Zero-Shot Unseen-Vocoder & Cross-Corpus Generalization:** Achieves **`1.03% ± 0.28%` EER** (`0.9990 ± 0.0004` AUC) on unseen ASVspoof 2019 LA attacks and **`6.40%` EER** (`0.9833` AUC) zero-shot across 148,176 ASVspoof 2021 LA utterances without retraining.
4. **Acoustic Layer Discovery & Edge Speed:** Learned layer weights establish that the lowest transformer layers (**`L1–L4` = `58.2%`** total weight) encode most spoofing cues, while single-threaded CPU inference runs in **`340 ms`** (`RTF = 0.085`).

---

## The Zero-Shot Problem & The `10.48%` Spectrogram Ceiling

Most anti-spoofing failures trace back to two design choices:

- **Spectral Information Bottleneck:** Converting raw waveforms into Mel spectrograms, MFCCs, or CQCCs smooths over short-time frames and strips phase continuity — precisely where neural vocoders (WaveNet, WaveRNN, WaveGlow, codec vocoders) leave sub-frame discontinuities.
- **Overfitting vs. Catastrophic Forgetting:** Models trained from scratch (`RawNet2`, `AASIST`) lack prior exposure to natural human speech acoustics and overfit to `A01–A06` artifacts. Conversely, fine-tuning all `~95M` weights of a pre-trained speech model (`Wav2Vec2` / `WavLM`) overwrites those generalizable priors on a small spoofing dataset (`2,580` bona fide utterances in ASVspoof 2019 LA).

Reframing the task around a **completely frozen** self-supervised speech encoder flips the learning objective: instead of memorizing what six training vocoders sound like, the `214K`-parameter head learns to detect **out-of-distribution deviations from the natural human speech manifold** learned by the foundation model during pre-training.

<div align="center">
  <img src="docs/figures/prior_methods_comparison.png" alt="Comparison of Prior Voice Anti-Spoofing Paradigms vs. Frozen WavLM" width="82%" />
  <p><sub><strong>Prior Anti-Spoofing Paradigms vs. Frozen WavLM:</strong> Hand-crafted filterbanks fail on unseen vocoders, from-scratch networks lack speech priors, full SSL fine-tuning risks catastrophic forgetting (~95M weights), and Whisper encoders are too heavy for CPU edge deployment.</sub></p>
</div>

---

## Architecture (`W2VDeepfakeDetectorV2`)

<div align="center">
  <img src="docs/figures/architecture.png" alt="W2VDeepfakeDetectorV2 Architecture Diagram" width="68%" />
</div>

### How Each Stage Works

1. **Waveform Standardization:** Input audio is resampled to **16 kHz** mono and standardized to a **4-second window (`64,000` samples)** via zero-padding or random cropping during training and center cropping during evaluation. Waveforms are zero-mean, unit-variance normalized with `Wav2Vec2FeatureExtractor`.
2. **Frozen `microsoft/wavlm-base-plus` Backbone (`89.6M` params, `requires_grad=False`):** Extracts frame-level hidden states $\{h_i\}_{i=1}^{12}$, each of shape `[B, T, 768]`, from all 12 transformer layers. Keeping these weights frozen eliminates catastrophic forgetting and cuts optimizer memory overhead.
   - *Why WavLM over Wav2Vec2?* Wav2Vec2 learns masked latent prediction on clean speech; **WavLM** uses a denoising pre-training objective over deliberately mixed/overlapped speech, sharpening its sensitivity to subtle vocoder waveform anomalies (`1.03%` vs. `1.42%` EER).
3. **Learned 12-Layer Softmax Weighted Sum ($w \in \mathbb{R}^{12}$):**
   $$h_{\text{weighted}} = \sum_{i=1}^{12} \tilde{w}_i \cdot h_i, \qquad \tilde{w}_i = \frac{\exp(w_i)}{\sum_{j=1}^{12}\exp(w_j)}$$
   This avoids picking a single layer blindly and yields an interpretable distribution over acoustic, phonemic, and semantic transformer depths.
4. **Single-Query Attention Pooling ($w_a \in \mathbb{R}^{768}$):**
   $$\alpha_t = \frac{\exp(w_a^\top h_t)}{\sum_{t'=1}^{T} \exp(w_a^\top h_{t'})}, \qquad z = \sum_{t=1}^{T} \alpha_t h_t \in \mathbb{R}^{768}$$
   Focuses the utterance vector $z$ on time steps carrying clear synthesis artifacts rather than diluting them with silence via uniform mean pooling.
5. **3-Layer MLP Classifier & Class-Imbalance Loss:** Projects $z$ through `768 → 256 → 64 → 1` (`GELU`, `Dropout(0.1)`). Training uses AdamW (`lr = 1e-3`, cosine annealing, `weight_decay = 1e-4`, 10 epochs, batch size `16`) with weighted `BCEWithLogitsLoss`, scaling the majority spoof class by $w_{\text{pos}} = \frac{N_{\text{bonafide}}}{N_{\text{spoof}}} = \frac{2580}{22800} \approx 0.113$.

| Component | Total Params | Trainable Params | Role |
|---|---:|---:|---|
| `WavLM-base-plus` Encoder | 89,645,952 | **0** (frozen) | 12-layer speech representation prior |
| Layer Weight Vector ($w \in \mathbb{R}^{12}$) | 12 | **12** | Learns optimal depth weighting |
| Single-Query Attention Pooling | 769 | **769** | Frame-level artifact weighting |
| 3-Layer MLP (`768→256→64→1`) | ~213,825 | **~213,825** | Non-linear spoofing classification |
| **Total (`W2VDeepfakeDetectorV2`)** | **~89.86M** | **~214K** | **`420×` fewer trainable params** than full fine-tuning (`26.81 GFLOPs` / 4s clip) |

> **Repository implementations:** The Phase 15 `WavLMDeepfakeDetectorV2` model and training/evaluation pipeline live in [`notebooks/phase15_cell1_arch.py`](notebooks/phase15_cell1_arch.py) and [`notebooks/gen_phase15_crossdataset.py`](notebooks/gen_phase15_crossdataset.py). The Phase 11 single-pass `Wav2Vec2` detector (`W2VDeepfakeDetector`) and FastAPI inference stack live in [`src/models/wav2vec_model.py`](src/models/wav2vec_model.py) and [`src/deployment/`](src/deployment/). The earlier Phases 1–10 multi-spectrogram `CIA-FG` codebase lives in [`src/`](src/). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full module map.

---

## Benchmark Results

### 1. State-of-the-Art Comparison (ASVspoof 2019 LA & Zero-Shot 2021 LA)

All our `2019 LA` numbers are **5-seed mean ± std** on the official evaluation set (`7,355` bona fide, `63,882` spoofed across `A07–A19`). `2021 LA` evaluates the trained `2019 LA` model directly across **`148,176` utterances** with zero retraining ([`paper_numbers.json`](Results/phase15outputs/paper_numbers.json), [`cross_dataset_results.json`](Results/phase15outputs/cross_dataset_results.json)).

| System | ASVspoof 2019 EER (%) ↓ | minDCF (0.05) ↓ | ASVspoof 2021 EER (%) ↓ | Trainable Params |
|---|---:|---:|---:|---:|
| LFCC-GMM (ASVspoof 2019 Baseline) | 8.09 | 0.2116 | — | Classical |
| CQCC-GMM (ASVspoof 2019 Baseline) | 9.57 | 0.2366 | — | Classical |
| RawNet2 (Tak et al., 2021) | 5.31 | 0.1213 | — | ~25M |
| AASIST (Jung et al., 2022) | 0.83 | 0.0275 | ~7.7 *(est., lit.)* | ~297K |
| Fine-tuned Wav2Vec2 (Wang & Yamagishi, 2021) | ~3.80 | ~0.09 | — | ~94.7M |
| Frozen `Wav2Vec2-base` (Ours, Phase 14) | 1.42 ± 0.43 | — | — | 214K |
| **Frozen `WavLM-base-plus` (Ours, Phase 15)** | **1.03 ± 0.28** | **0.0039 ± 0.0010** | **6.40** (`0.0247` minDCF) | **214K** |

**Key tradeoff:** `AASIST` edges out our system by `0.20 pp` on in-domain `2019 LA` (`0.83%` vs. `1.03%`), but is trained from scratch with no speech priors and degrades to `~7–8%` EER on `2021 LA`. Our frozen `WavLM` model trades `0.20 pp` in-domain for stronger cross-domain transfer (`6.40%` EER, `0.9833` AUC on 2021 LA) and `420×` parameter savings over fine-tuned SSL.

### 2. Visual Analysis (Layer Weights, Latent Space, Training, Ablations)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig1_layer_weights_wavlm.png" alt="WavLM Layer Weights" width="100%" />
      <p><strong>Figure 1 — Where Spoofing Cues Live:</strong> Acoustic lower layers (<code>L1–L4</code>) capture <strong>58.21%</strong> of the learned softmax weight (peaking at <code>L3 = 0.210</code>, <code>L2 = 0.164</code>), whereas phonemic (<code>L5–L8</code>: 23.02%) and semantic layers (<code>L9–L12</code>: 18.78%) contribute far less. Deepfake cues are acoustic, not linguistic.</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig2_tsne_wavlm.png" alt="WavLM Frozen Latent Space t-SNE" width="100%" />
      <p><strong>Figure 2 — Frozen Latent Space (t-SNE):</strong> Qualitative projection of <code>z ∈ ℝ⁷⁶⁸</code> across bona fide and all 13 unseen attacks (<code>A07–A19</code>). Genuine speech forms a compact cluster without any encoder fine-tuning; Griffin-Lim attacks sit furthest away, while WaveRNN/WaveGlow sit closer to real speech.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig3_training_curve.png" alt="Training Dynamics" width="100%" />
      <p><strong>Figure 3 — 10-Epoch Convergence (Seed 42):</strong> Training loss drops steeply and plateaus by epochs 6–7 under AdamW (<code>lr=1e-3</code>, cosine annealing). Seed 42 reaches <strong>0.8961% EER</strong> and <strong>0.9995 AUC</strong>; 5-seed EERs are <code>1.32%, 0.65%, 1.33%, 0.76%, 1.06%</code>.</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase15outputs/fig4_ablation.png" alt="Architecture Ablations" width="100%" />
      <p><strong>Figure 4 — Structural Ablations:</strong> Unfreezing the encoder (3-layer) degrades EER from <strong>1.03% → 1.63%</strong>, confirming catastrophic forgetting. A 3-layer MLP outperforms both an under-capacity 1-layer head (<strong>2.96%</strong>) and an over-parameterized 5-layer head (<strong>1.14%</strong>).</p>
    </td>
  </tr>
</table>

### 3. Per-Attack Vocoder Analysis (`A07–A19`)

Evaluated on the ASVspoof 2019 LA evaluation partition ([`per_attack_wavlm.json`](Results/phase15outputs/per_attack_wavlm.json)):

| Attack | Synthesis / Vocoder Type | Spoof Clips | EER (%) ↓ | minDCF ↓ | AUC ↑ | Difficulty Observation |
|---|---|---:|---:|---:|---:|---|
| `A07` | Griffin-Lim (vocoder-free) | 2,489 | 0.40 | 0.0021 | 0.9998 | Near-zero error; strong phase artifacts |
| `A08` | WaveNet vocoder | 2,544 | 1.64 | 0.0062 | 0.9922 | Harder neural waveform synthesis |
| `A09` | Griffin-Lim (vocoder-free) | 2,502 | 0.03 | 0.0001 | 1.0000 | Near-perfect separation |
| `A10` | WaveRNN vocoder | 2,531 | 2.30 | 0.0105 | 0.9846 | Hardest attack in evaluation set |
| `A11` | Griffin-Lim (vocoder-free) | 2,576 | 0.19 | 0.0009 | 1.0000 | Near-perfect separation |
| `A12` | WaveNet vocoder | 2,500 | 0.19 | 0.0011 | 1.0000 | Well-separated despite neural vocoder |
| `A13` | Griffin-Lim (vocoder-free) | 2,502 | 0.00 | 0.0000 | 1.0000 | 0.00% EER |
| `A14` | WaveGlow vocoder | 2,517 | 0.35 | 0.0014 | 0.9999 | Flow-based vocoder cleanly flagged |
| `A15` | WaveRNN vocoder | 2,542 | 0.91 | 0.0058 | 0.9984 | Sub-1% EER on WaveRNN variant |
| `A16` | Waveform concatenation | 2,488 | 0.19 | 0.0009 | 0.9999 | Concatenation seams clearly detected |
| `A17` | Neural vocoder (hybrid) | 2,483 | 0.95 | 0.0038 | 0.9986 | Sub-1% EER |
| `A18` | Waveform filtering | 2,571 | 1.18 | 0.0059 | 0.9970 | Low error rate |
| `A19` | WaveRNN vocoder | 2,528 | 0.41 | 0.0013 | 0.9995 | Sub-0.5% EER |

### 4. Computational & Edge Efficiency

Measured on an **Intel Core i7-11800H CPU (16 GB RAM)** running single-threaded float32 PyTorch inference without GPU, ONNX export, or quantization ([`efficiency_metrics.json`](Results/phase14outputs/efficiency_metrics.json)):

- **Compute cost:** `26.81 GFLOPs` per 4-second clip
- **CPU latency:** **`340 ms`** (`339.95 ms`) per 4-second audio window → **`RTF = 0.085` (`11.8×` faster than real-time)**
- **Memory footprint:** `~360 MB` for the frozen float32 encoder + `<1 MB` for the `214K`-parameter head

---

## Telephony Codec & Spectrogram Studies (Phases 1–10)

Prior to adopting frozen SSL representations, Phases 1–10 built and stress-tested **CIA-FG** — a multi-view spectrogram (`Mel`, `CQT`, `Phase + Group Delay`) Transformer/Conformer system evaluated across five real telephony codecs (`G.711 μ-law`, `G.711 A-law`, `AMR-NB`, `GSM-FR`, `Opus`), SNR/packet-loss grids, and probability calibration. Those experiments established the `10.48%` EER spectral bottleneck that drove the Phase 11–15 redesign.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase1outputs/phase3outputs/gating_heatmap.png" alt="Phase 3 Gating Collapse" width="100%" />
      <p><strong>Phase 3 Codec Gate Collapse:</strong> Softmax branch weights converged to identical constants across all five codecs (<code>Mel=0.256, CQT=0.416, Phase=0.328</code>).</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase6outputs/phase6_degradation_heatmap.png" alt="Phase 6 SNR and Packet Loss Grid" width="100%" />
      <p><strong>Phase 6 Channel Stress Test:</strong> EER across SNR (30 / 20 / 10 dB) × packet loss (0% / 5% / 15%), spanning <code>6.48%</code> (cleanest) to <code>11.67%</code> (worst).</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="Results/phase1outputs/phase3outputs/codec_eer.png" alt="Phase 3 Per-Codec EER" width="100%" />
      <p><strong>Phase 3 Per-Codec EER:</strong> Uniform <code>7.39%–7.99%</code> EER across codecs (overall <code>7.69%</code>) before resampled evaluation exposed generalization gaps.</p>
    </td>
    <td width="50%" valign="top">
      <img src="Results/phase8outputs/calibration_curve.png" alt="Phase 8 Calibration Curve" width="100%" />
      <p><strong>Phase 8 Calibration:</strong> Temperature scaling (<code>T = 0.6095</code>) reduced ECE from <code>0.073 → 0.052</code> (<code>0.0466</code> at optimal threshold <code>0.360</code>), confirming the <code>10.48%</code> spectral EER floor.</p>
    </td>
  </tr>
</table>

The full gallery of **all 19 result charts** across Phases 1–15 is documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/PushkarPrabhath27/Deepfake-voice-detector.git
cd Deepfake-voice-detector

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Full training & evaluation stack
pip install -r requirements.txt
pip install transformers>=4.35.0
pip install -e .

# Lightweight inference-only environment
pip install -r requirements_inference.txt
```

System packages `ffmpeg` and `libsndfile1` are required for telephony codec simulation and audio decoding.

### 2. Run Unit Tests

```bash
pytest tests/unit/ -v
```

### 3. Run Inference (CLI, FastAPI, or Docker Compose)

Place your trained `.pt` checkpoint at `models/w2v_best.pt` (or set `MODEL_PATH`):

```bash
# Single-file CLI inference
python src/deployment/inference.py path/to/audio.wav --model models/w2v_best.pt --device cpu

# FastAPI server (GET /health, GET /version, GET /metrics, POST /detect, POST /predict)
export MODEL_PATH=models/w2v_best.pt
uvicorn src.deployment.fastapi_server:app --host 0.0.0.0 --port 8000

# Full Docker Compose stack (FastAPI + Redis + Prometheus + Grafana)
docker compose up --build
```

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) for endpoint payloads, `DecisionEngine` risk tiers, Prometheus scraping, and privacy controls (`log_raw_audio: false`).

### 4. Reproduce Paper Experiments & Figures

```bash
# 1. Verify frozen WavLM architecture (~214K trainable params)
python notebooks/phase15_cell1_arch.py

# 2. Regenerate paper figures & tables from Results/phase15outputs/
python scripts/b1_verify_seed_stats.py
python scripts/b2_per_attack_wavlm.py
python scripts/b3_generate_all_figures.py
python scripts/b4_build_comparison_table.py

# 3. Run automated submission verification
python scripts/b8_final_checklist.py
```

Dataset download instructions (ASVspoof 2019 LA, ASVspoof 2021 LA) and LaTeX build commands are in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Known Limitations & Future Work

As detailed in Section V of the paper:

- **Fixed 4-second window:** Utterances shorter than 4 s are zero-padded and longer calls are center-cropped at inference; streaming sliding-window inference is planned for continuous call-center audio.
- **English-only SSL pre-training:** `WavLM-base-plus` and `Wav2Vec2-base` were pre-trained on English corpora (LibriLight, VoxPopuli); multilingual evaluation using `XLS-R` on `ASVspoof 5` and `MLAAD` is future work.
- **Adversarial & codec robustness:** Closing the `5.37 pp` cross-corpus shift between 2019 LA (`1.03%`) and 2021 LA (`6.40%`) with codec-augmented training and formal adversarial testing (`ADD 2023`, `CodecFake`) remains open.

---

## Repository Layout & Documentation

```text
Deepfake-voice-detector/
├── .github/workflows/ci.yml        # Python 3.10 & 3.11 CI unit test matrix
├── configs/                        # Audio, training, and deployment YAML configs
├── docker/                         # Prometheus & Grafana provisioning configs
├── docs/
│   ├── figures/                    # Architecture & method comparison diagrams
│   ├── ARCHITECTURE.md             # W2VDeepfakeDetectorV2 & CIA-FG specifications
│   ├── DEPLOYMENT.md               # FastAPI, Docker Compose, security & privacy controls
│   ├── EXPERIMENTS.md              # Phase 1–15 log with all 19 figures & JSON metrics
│   └── REPRODUCIBILITY.md          # Dataset setup, scripts, and LaTeX compilation
├── notebooks/                      # Kaggle Phase 1–15 notebooks & generator scripts
├── paper/                          # IEEEtran LaTeX source (main.tex, references.bib)
├── Results/                        # Verified evaluation JSONs, CSV/TeX tables, PNG/PDF charts
├── scripts/                        # Training, evaluation, figure gen, and checklist CLI
├── src/                            # Modular preprocessing, features, models, deployment
└── tests/                          # Unit, integration, and adversarial test suites
```

Additional project files: [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CITATION.cff`](CITATION.cff)

---

## Citation

If you build on this codebase or benchmark results, please cite the IEEE NETCRYPT 2026 paper (DOI/URL will be updated upon IEEE Xplore publication):

```bibtex
@inproceedings{prabhath2026zeroshot,
  title     = {Zero-Shot Deepfake Voice Detection via Frozen Self-Supervised Representations: A Lightweight Edge-Deployable Architecture},
  author    = {Prabhath R, Pushkar and Reddy, V Sonika and Miryala, Sai Nithya and Thiyam, Bidyapathi},
  booktitle = {Proceedings of the IEEE International Conference on Network and Cryptology (NETCRYPT 2026)},
  year      = {2026},
  note      = {Accepted; IEEE Xplore publication link pending}
}
```

## License

Released under the [MIT License](LICENSE).
