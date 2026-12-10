# Codec-Identity-Aware Adaptive Feature Gating for Telephone Deepfake Detection

*Submission target: ICASSP 2027 / Interspeech 2026*

---

## Abstract (~150 words)

Voice deepfakes pose an escalating threat to call-center identity verification systems, yet existing detection approaches fail to account for the codec-specific spectral corruption inherent to telephone channels. We propose **Codec-Identity-Aware Adaptive Feature Gating (CIA-FG)**, a novel fusion mechanism that leverages a parallel codec classifier to dynamically re-weight multi-view spectrogram branches — Mel, CQT, and Phase+GroupDelay — based on detected codec identity. Our system further incorporates MC Dropout uncertainty estimation to modulate branch weights by prediction reliability, and Elastic Weight Consolidation for continual adaptation to new attack types without catastrophic forgetting. On ASVspoof 2019 LA, our full system achieves an EER of X.XX%, outperforming the ablated no-gating baseline by Y.YY% absolute. Per-codec analysis confirms that adaptive gating reduces EER variance across codec types from Z.ZZ to W.WW. The system operates in real-time (p95 latency < 150ms) and is deployable via a production-ready Docker container.

---

## 1. Introduction

- Rising threat of voice deepfakes targeting call center identity verification
  - Statistics on financial fraud losses (cite industry reports)
  - Voice cloning tools becoming commoditized and accessible
- Current detection systems are insufficient for telephony
  - Single-view spectral analysis misses codec-specific artifacts
  - No uncertainty quantification → false confidence
  - No codec awareness → performance varies wildly by channel
- Gap: No existing system combines multi-view analysis, codec-aware fusion, uncertainty estimation, AND continual learning
- **Our contributions** (numbered):
  1. CIA-FG: A novel codec-aware adaptive gating mechanism for multi-spectrogram fusion
  2. Uncertainty-modulated fusion via MC Dropout that downweights unreliable branches
  3. A complete production-deployable system for real-time telephony deepfake detection
  4. Systematic evaluation showing codec-robust performance across 5 codec types

---

## 2. Related Work

### 2.1 Deepfake Audio Detection
- LCNN (Lavrentyeva et al., 2019)
- RawNet2 (Tak et al., 2021)
- AASIST (Jung et al., 2022)
- Limitation: single spectrogram view, no codec modeling

### 2.2 Multi-View Spectral Analysis
- Zhang et al. (2023): Multi-resolution features
- Limitation: static fusion, no adaptive weighting

### 2.3 Uncertainty Estimation in Audio
- Kumar et al. (2024): Bayesian approaches
- MC Dropout (Gal & Ghahramani, 2016)
- Limitation: not used for fusion weighting

### 2.4 Continual Learning for Anti-Spoofing
- Park et al. (2024): Rehearsal-based approaches
- EWC (Kirkpatrick et al., 2017)
- Limitation: not combined with codec-aware detection

### 2.5 Research Gap
- **None** of the above combines all four elements + codec awareness in a single system

---

## 3. Proposed Method

### 3.1 Telephone Channel Simulation
- 6-step degradation: downsample → codec → noise → reverb → packet loss → μ-law
- 5 codec types: G.711 μ-law, G.711 A-law, AMR-NB, Opus, GSM
- Rationale: each codec corrupts spectral information in distinct ways

### 3.2 Multi-Spectrogram Representation
- **Mel spectrogram** [128 × 201]: broad spectral energy — best for G.711 (filter bank artifacts)
- **CQT** [84 × 201]: harmonic structure — best for AMR-NB (ACELP coding artifacts)
- **Phase + Group Delay** [2 × 257 × 201]: phase coherence — best for Opus (CELT+SILK)

### 3.3 Transformer Branch Architecture
- PatchEmbedding: [B, C, F, T] → [B, T, d_model]
- Pre-norm TransformerEncoder (4 layers, 8 heads, d_model=256)
- Learned positional encoding
- Per-branch binary classification head (real vs. spoof)

### 3.4 Codec Identity Classifier
- Parallel MLP classifier on pooled features
- Soft probabilities P(codec | features) via softmax
- Gate mapping:
  - g_mel = P(G.711_μ) + P(G.711_A)
  - g_cqt = P(AMR-NB) + P(GSM)
  - g_phase = P(Opus)

### 3.5 Codec-Aware Adaptive Fusion (CIA-FG) — Mathematical Core

Given branch means μ_i, variances σ²_i (from MC Dropout), and codec gates g_i:

```
mc_weight_i = 1 / (σ²_i + ε)                    [inverse variance weighting]
combined_weight_i = g_i × mc_weight_i             [modulated by codec gate]
w_i = combined_weight_i / Σ(combined_weight_j)    [normalization]
μ_fused = Σ(w_i × μ_i)                            [weighted mean]
σ²_fused = Σ(w²_i × σ²_i)                         [propagated uncertainty]
confidence = clip(1 - √σ²_fused, 0, 1)            [confidence score]
```

### 3.6 MC Dropout Uncertainty Estimation
- T=30 stochastic forward passes in eval mode
- Per-branch mean and variance estimation
- Uncertainty modulates branch weights (unreliable branches get lower weight)

### 3.7 Continual Learning with EWC
- Fisher Information Matrix regularization (λ=1000)
- Per-codec memory buffer (200 samples/codec)
- Prevents catastrophic forgetting on original codecs when adapting to new ones

---

## 4. Experimental Setup

### 4.1 Datasets
- **ASVspoof 2019 LA** (primary evaluation)
- **ASVspoof 2021 DF** (cross-dataset evaluation)
- **LibriSpeech** (bonafide augmentation)

### 4.2 Metrics
- Equal Error Rate (EER)
- Minimum Detection Cost Function (min-DCF, p_target=0.05)
- Expected Calibration Error (ECE)
- Per-codec EER (fairness metric)

### 4.3 Training Details
- AdamW (lr=1e-4, β₁=0.9, β₂=0.999, weight_decay=1e-5)
- Cosine annealing with 5-epoch linear warmup
- Gradient accumulation (4 steps → effective batch 128)
- AMP (float16), gradient clipping (max_norm=1.0)
- SpecAugment: F=15×2, T=35×2

---

## 5. Results

### 5.1 Main Results Table
- Compare vs. LCNN, RawNet2, AASIST baselines
- Report EER, min-DCF, ECE for each

### 5.2 Ablation Study (Table)
| Variant | EER ↓ | min-DCF ↓ | ECE ↓ |
|---------|-------|-----------|-------|
| Full model (proposed) | — | — | — |
| No codec gating | — | — | — |
| No MC Dropout | — | — | — |
| Mel only | — | — | — |
| CQT only | — | — | — |
| Phase only | — | — | — |
| Mel + CQT | — | — | — |
| Mel + Phase | — | — | — |
| No EWC | — | — | — |
| No continual learning | — | — | — |

### 5.3 Per-Codec Analysis
- Bar chart with error bars (3 seeds)
- Demonstrate codec robustness: max-min EER spread

### 5.4 Continual Learning Results
- EER on original test set before/after adaptation
- Forgetting rate comparison: EWC vs. plain fine-tuning

### 5.5 Calibration Analysis
- Reliability diagram comparison
- ECE improvement with MC Dropout + label smoothing

---

## 6. Ethical Considerations

- **Privacy:** No raw audio stored — features only; speaker IDs hashed
- **Fairness:** EER balanced across codec groups (ratio < 1.5)
- **Human-in-the-loop:** Uncertain predictions flagged for manual review (never auto-blocked)

---

## 7. Conclusion and Future Work

- Summary of CIA-FG contribution and key results
- Future: extend to real-time streaming, new codec support, multilingual evaluation
- Code and models available at [repository URL]

---

## Figures

1. **System architecture block diagram** — full pipeline from audio to decision
2. **ROC curves** — ablation variants overlay
3. **DET curves** — per-codec performance (log-log scale)
4. **Calibration reliability diagram** — proposed vs. naive
5. **Per-codec EER bar chart** — with error bars (3 seeds)
6. **Codec gate weight heatmap** — average weights per branch per codec

All figures: 300 DPI, IEEE double-column format (3.5" width), consistent color palette.

---

## Ablation Hypotheses

| ID | Hypothesis | Expected Result |
|----|-----------|-----------------|
| H1 | Codec-aware gating improves EER | Full < No-gating |
| H2 | Phase branch adds unique info | Mel+CQT < Full |
| H3 | MC Dropout improves calibration | ECE_MC < ECE_fixed |
| H4 | Multi-view > single view | Full < min(single) |
| H5 | EWC prevents forgetting | EWC_forget < FT_forget |
| H6 | System is codec-robust | max-min EER < 0.05 |
