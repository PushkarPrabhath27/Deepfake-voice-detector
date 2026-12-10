# Experimental Progression & Visual Results (Phases 1–15)

This document catalogs every verified experimental phase and result chart stored in [`Results/`](../Results/).

---

## Phase Summary Timeline

| Phase | System / Focus | Dataset / Split | Key Outcome | Source Artifact |
|---|---|---|---|---|
| **Phase 1** | Multi-spectrogram dataset pipeline | ASVspoof + telephony sim | Balanced manifests & channel metadata | [`Results/phase1outputs/pipeline_stats.png`](../Results/phase1outputs/pipeline_stats.png) |
| **Phase 3** | CIA-FG multi-branch baseline | Telephony-degraded eval | `7.69%` EER (`7.39%–7.99%` across 5 codecs); gate collapse observed | [`Results/phase1outputs/phase3outputs/codec_eer.png`](../Results/phase1outputs/phase3outputs/codec_eer.png) |
| **Phase 5** | Per-codec oracle & thresholds | Telephony-degraded eval | Per-codec thresholds clustered `0.5382–0.5576` (`11.21%` EER) | [`Results/phase5outputs/codec_thresholds.json`](../Results/phase5outputs/codec_thresholds.json) |
| **Phase 6** | SNR & packet-loss stress grid | 5,000-sample grid | `6.48%` EER (30 dB, 0% PLR) → `11.67%` EER (10 dB, 15% PLR) | [`Results/phase6outputs/phase6_degradation_results.json`](../Results/phase6outputs/phase6_degradation_results.json) |
| **Phase 7** | Resampled full evaluation | 10,000 samples | `10.89%` EER, `0.9479` AUC, `0.1554` ECE, `64.0 ms` mean latency | [`Results/phase7outputs/phase7_final_report.json`](../Results/phase7outputs/phase7_final_report.json) |
| **Phase 8** | Conformer + SupCon + calibration | Resampled eval | `10.48%` EER floor (`threshold=0.36`, `T=0.6095`, `ECE=0.0466`) | [`Results/phase8outputs/FINAL_METRICS.json`](../Results/phase8outputs/FINAL_METRICS.json) |
| **Phase 11–14** | Frozen `Wav2Vec2-base` (V1/V2) | ASVspoof 2019 LA | `1.42% ± 0.43%` EER, `340 ms` CPU latency (`11.8×` real-time) | [`Results/phase14outputs/efficiency_metrics.json`](../Results/phase14outputs/efficiency_metrics.json) |
| **Phase 15** | **Frozen `WavLM-base-plus` (V2)** | **ASVspoof 2019 & 2021 LA** | **`1.03% ± 0.28%` EER (2019)**, **`6.40%` EER (2021 zero-shot)** | [`Results/phase15outputs/paper_numbers.json`](../Results/phase15outputs/paper_numbers.json) |

---

## Part A — IEEE NETCRYPT 2026 Champion Results (Phase 15: Frozen WavLM)

### Headline Metrics & 5-Seed Reliability

From [`Results/phase15outputs/wavlm_5seed_results.json`](../Results/phase15outputs/wavlm_5seed_results.json), [`wavlm_per_seed_full.json`](../Results/phase15outputs/wavlm_per_seed_full.json), and [`cross_dataset_results.json`](../Results/phase15outputs/cross_dataset_results.json):

- **ASVspoof 2019 LA (5 seeds):** `1.3188%`, `0.6526%`, `1.3324%`, `0.7614%`, `1.0605%` → **mean `1.0252%` (`1.03% ± 0.28%`)**, mean AUC **`0.9990 ± 0.0004`**, mean minDCF **`0.003922 ± 0.0010`**.
- **Seed 42 checkpoint:** `0.8961%` EER, `0.003922` minDCF, `0.999515` AUC.
- **ASVspoof 2021 LA (Zero-Shot, 148,176 utterances):** **`6.40%` EER** (`6.3996%`), **`0.0247` minDCF** (`0.024735`), **`0.9833` AUC** (`+5.37 pp` shift vs. 2019 LA without retraining).
- **Layer Weight Distribution ([`wavlm_layer_weights.json`](../Results/phase15outputs/wavlm_layer_weights.json)):**
  - Acoustic layers (`L1–L4`): **58.21%** (`0.0988`, `0.1643`, **`0.2101`**, `0.1089`)
  - Phonemic layers (`L5–L8`): **23.02%** (`0.0670`, `0.0570`, `0.0523`, `0.0539`)
  - Semantic layers (`L9–L12`): **18.78%** (`0.0572`, `0.0502`, `0.0396`, `0.0408`)

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase15outputs/fig1_layer_weights_wavlm.png" alt="WavLM Layer Weights" width="100%" />
      <p><em>Phase 15 — Layer importance (<code>fig1_layer_weights_wavlm.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase15outputs/fig2_tsne_wavlm.png" alt="WavLM t-SNE" width="100%" />
      <p><em>Phase 15 — Frozen latent t-SNE across A07–A19 (<code>fig2_tsne_wavlm.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase15outputs/fig3_training_curve.png" alt="Training Dynamics" width="100%" />
      <p><em>Phase 15 — 10-epoch training curve, Seed 42 (<code>fig3_training_curve.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase15outputs/fig4_ablation.png" alt="Architecture Ablation" width="100%" />
      <p><em>Phase 15 — Frozen vs. unfrozen and head depth ablation (<code>fig4_ablation.png</code>)</em></p>
    </td>
  </tr>
</table>

---

## Part B — Phase 13–14 Exploratory & Wav2Vec2-Base Figures

Before finalizing WavLM-base-plus in Phase 15, Phases 13 and 14 validated the frozen 12-layer weighted-sum + attention-pooling architecture using `facebook/wav2vec2-base` (`1.42% ± 0.43%` EER; `26.81 GFLOPs`; `339.95 ms` latency; `11.77×` RTF):

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase13_outputs/layer_weights.png" alt="Phase 13 Layer Weights" width="100%" />
      <p><em>Phase 13 — Initial layer weight distribution (<code>layer_weights.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase13_outputs/tsne_clusters.png" alt="Phase 13 t-SNE Clusters" width="100%" />
      <p><em>Phase 13 — Latent space t-SNE clusters (<code>tsne_clusters.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img src="../Results/phase14outputs/fig1_layer_weights.png" alt="Phase 14 Wav2Vec2 Layer Weights" width="100%" />
      <p><em>Phase 14 — Wav2Vec2 layer weights</em></p>
    </td>
    <td width="33%" valign="top">
      <img src="../Results/phase14outputs/fig3_training_curve.png" alt="Phase 14 Wav2Vec2 Training Curve" width="100%" />
      <p><em>Phase 14 — Wav2Vec2 training curve</em></p>
    </td>
    <td width="33%" valign="top">
      <img src="../Results/phase14outputs/fig4_ablation.png" alt="Phase 14 Wav2Vec2 Ablation" width="100%" />
      <p><em>Phase 14 — Wav2Vec2 ablation</em></p>
    </td>
  </tr>
</table>

---

## Part C — Phases 1–8 Spectrogram & Telephony Codec Studies

### Phase 1 & Phase 3: Data Pipeline & CIA-FG Multi-Branch Evaluation

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase1outputs/pipeline_stats.png" alt="Phase 1 Pipeline Stats" width="100%" />
      <p><em>Phase 1 — Dataset split and preprocessing statistics (<code>pipeline_stats.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/phase3improvementimage.png" alt="Phase 3 Improvement Comparison" width="100%" />
      <p><em>Phase 3 — Baseline vs. CIA-FG comparison (<code>phase3improvementimage.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/codec_eer.png" alt="Phase 3 Per-Codec EER" width="100%" />
      <p><em>Phase 3 — Per-codec EER (<code>7.69%</code> overall)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/gating_heatmap.png" alt="Phase 3 Gating Heatmap" width="100%" />
      <p><em>Phase 3 — Gating weight collapse across codecs (<code>0.256 / 0.416 / 0.328</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="33%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/roc_curve.png" alt="Phase 3 ROC Curve" width="100%" />
      <p><em>Phase 3 — ROC curve</em></p>
    </td>
    <td width="33%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/confusion_matrix.png" alt="Phase 3 Confusion Matrix" width="100%" />
      <p><em>Phase 3 — Confusion matrix</em></p>
    </td>
    <td width="33%" valign="top">
      <img src="../Results/phase1outputs/phase3outputs/score_distribution.png" alt="Phase 3 Score Distribution" width="100%" />
      <p><em>Phase 3 — Score distribution</em></p>
    </td>
  </tr>
</table>

### Phase 5 & Phase 6: Codec Oracle & SNR / Packet-Loss Robustness

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase5outputs/phase5_results.png" alt="Phase 5 Codec Oracle Results" width="100%" />
      <p><em>Phase 5 — Per-codec threshold & oracle results (<code>phase5_results.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase5outputs/phase5_score_distributions.png" alt="Phase 5 Score Distributions" width="100%" />
      <p><em>Phase 5 — Per-codec score distributions (<code>phase5_score_distributions.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td colspan="2" valign="top">
      <img src="../Results/phase6outputs/phase6_degradation_heatmap.png" alt="Phase 6 Degradation Heatmap" width="100%" />
      <p><em>Phase 6 — EER heatmap across SNR (30 / 20 / 10 dB) × Packet Loss Rate (0% / 5% / 15%)</em></p>
    </td>
  </tr>
</table>

### Phase 7 & Phase 8: Resampled Evaluation, Conformer+SupCon & Calibration

In Phase 7 (`n = 10,000`), global EER settled at `10.89%` (`AUC = 0.9479`, `minDCF = 0.0155`, `ECE = 0.1554`). In Phase 8, threshold sweep (`0.360`), temperature scaling (`T = 0.6095`), and isotonic calibration established the **10.48% EER floor** across spectrogram architectures, directly motivating the Phase 11–15 frozen SSL redesign.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase7outputs/phase7_roc_curve.png" alt="Phase 7 ROC Curve" width="100%" />
      <p><em>Phase 7 — ROC curve on 10K resampled telephony test set (<code>phase7_roc_curve.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase8outputs/distribution_gap.png" alt="Phase 8 Distribution Gap" width="100%" />
      <p><em>Phase 8 — Val/test score distribution gap (<code>distribution_gap.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase8outputs/calibration_curve.png" alt="Phase 8 Temperature Scaling Calibration" width="100%" />
      <p><em>Phase 8 — Temperature scaling reliability diagram (ECE 0.073 → 0.052)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase8outputs/isotonic_calibration_curve.png" alt="Phase 8 Isotonic Calibration" width="100%" />
      <p><em>Phase 8 — Isotonic regression calibration (<code>isotonic_calibration_curve.png</code>)</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="../Results/phase8outputs/threshold_sweep.png" alt="Phase 8 Threshold Sweep" width="100%" />
      <p><em>Phase 8 — Initial threshold sweep (<code>threshold_sweep.png</code>)</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="../Results/phase8outputs/threshold_sweep_final.png" alt="Phase 8 Final Threshold Sweep" width="100%" />
      <p><em>Phase 8 — Final threshold sweep confirming 10.48% EER floor at <code>0.360</code></em></p>
    </td>
  </tr>
</table>
