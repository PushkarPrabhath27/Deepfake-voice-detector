# Reproducibility Guide

Instructions to obtain datasets, verify architecture constraints, reproduce all IEEE NETCRYPT 2026 numbers/figures, and compile the LaTeX paper.

---

## 1. Datasets

### ASVspoof 2019 Logical Access (LA) — Primary Benchmark

- **Download:** University of Edinburgh DataShare (`https://datashare.ed.ac.uk/handle/10283/3336`)
- **Partitions used:**
  - Train: `2,580` bona fide + `22,800` spoofed utterances (`A01–A06`)
  - Evaluation: `7,355` bona fide + `63,882` spoofed utterances (`A07–A19`, including 11 unseen attacks)

### ASVspoof 2021 Logical Access (LA) — Cross-Dataset Zero-Shot Benchmark

- **Protocol & official evaluation software:** `https://github.com/asvspoof-challenge/2021`
- **Audio corpus:** Register at `https://www.asvspoof.org/database`
- **Evaluation size:** `148,176` utterances evaluated zero-shot without retraining or domain adaptation.

*(Optional telephony augmentation datasets referenced in `scripts/download_datasets.sh` / `CIA-FG` configs: LibriSpeech `train-clean-100` and MUSAN noise corpus.)*

---

## 2. Environment & Hardware

All CPU inference latency benchmarks reported in the paper were measured under the following configuration:

- **CPU:** Intel Core i7-11800H (16 GB RAM), single-threaded PyTorch float32 execution (no GPU, ONNX, or quantization)
- **Measured throughput:** `26.81 GFLOPs` per 4-second clip, `340 ms` latency, `RTF = 0.085` (`11.8×` faster than real-time)
- **Training runs:** Kaggle T4/P100 GPU notebooks in [`notebooks/`](../notebooks/) using 5 independent random seeds (`42` and 4 additional seeds in `wavlm_5seed_results.json`), AdamW (`lr=1e-3`, cosine annealing, `weight_decay=1e-4`), 10 epochs, batch size 16.

---

## 3. Reproducing Phase 15 (`W2VDeepfakeDetectorV2`) & Figures

1. **Architecture check:** Run [`notebooks/phase15_cell1_arch.py`](../notebooks/phase15_cell1_arch.py) to instantiate `WavLMDeepfakeDetectorV2` (`microsoft/wavlm-base-plus` frozen + 12-layer learned weighted sum + attention pooling + 3-layer MLP) and assert `~214K` trainable parameters.
2. **Cross-dataset evaluation:** Generate and run the Phase 15 evaluation pipeline via [`notebooks/gen_phase15_crossdataset.py`](../notebooks/gen_phase15_crossdataset.py).
3. **Efficiency & latency benchmark:**
   ```bash
   python scripts/efficiency_benchmark.py
   ```
4. **Regenerate all 4 paper figures and tables:**
   ```bash
   python scripts/b1_verify_seed_stats.py
   python scripts/b2_per_attack_wavlm.py
   python scripts/b3_generate_all_figures.py
   python scripts/b4_build_comparison_table.py
   ```
5. **Run automated submission checklist:**
   ```bash
   python scripts/b8_final_checklist.py
   ```

---

## 4. Compiling the Paper (`paper/main.tex`)

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Or run the helper script from the repository root:

```bash
python scripts/b7_compile_paper.py
```

If local LaTeX (`MiKTeX` / `TeX Live`) is not installed, upload `paper/` and the `Results/phase15outputs/` PDFs referenced via `\includegraphics` to Overleaf.
