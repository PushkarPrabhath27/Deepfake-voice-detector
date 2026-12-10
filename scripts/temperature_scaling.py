"""
Task 2.1 / 2.2 — Temperature Scaling + Reliability Diagram
============================================================
Implements Phase B of CIA_FG_FAANG_Plan.md:
  - Find optimal temperature T minimizing NLL on val set logits
  - Generate reliability diagram (before/after calibration)

Input:  Results/phase8outputs/val_logits.csv   (logits + labels from val set)
Output: Results/phase8outputs/temperature_T.json
        Results/phase8outputs/calibration_curve.png

Author: CIA-FG Engineering
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

ROOT       = Path(__file__).resolve().parent.parent
OUT_DIR    = ROOT / "Results" / "phase8outputs"
VAL_CSV    = OUT_DIR / "val_logits.csv"      # columns: logit, label
SCORES_CSV = OUT_DIR / "val_scores.csv"      # fallback: columns: score, label


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def binary_cross_entropy(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-8) -> float:
    """
    Compute binary cross-entropy loss.

    Args:
        probs:  Predicted probabilities in [0, 1].
        labels: Binary ground-truth labels.
        eps:    Log clipping epsilon.

    Returns:
        Scalar BCE loss.
    """
    p = np.clip(probs, eps, 1 - eps)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error.

    Args:
        probs:  Predicted probabilities.
        labels: Binary ground-truth labels.
        n_bins: Number of equal-width confidence bins.

    Returns:
        ECE as a float in [0, 1].
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece  = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc  = float(labels[mask].mean())
        conf = float(probs[mask].mean())
        ece += (mask.mean()) * abs(acc - conf)
    return float(ece)


def find_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """
    Task 2.1: Find optimal temperature T via NLL minimization on val set.

    Args:
        logits: Raw pre-sigmoid logits from the detector.
        labels: Binary ground-truth labels.

    Returns:
        Optimal T (expected 1.8–2.5 for ECE = 0.155).
    """
    def nll_loss(T: float) -> float:
        probs = sigmoid(logits / T)
        return binary_cross_entropy(probs, labels)

    result = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
    return float(result.x)


def generate_reliability_diagram(
    probs_before: np.ndarray,
    probs_after:  np.ndarray,
    labels:       np.ndarray,
    out_dir: Path,
) -> None:
    """
    Task 2.2: Generate calibration reliability diagram (before/after scaling).

    Shows 10-bin calibration curves for raw and temperature-scaled probabilities.
    Saves figure suitable for IEEE paper format.

    Args:
        probs_before: Raw (uncalibrated) probabilities.
        probs_after:  Temperature-scaled probabilities.
        labels:       Ground-truth binary labels.
        out_dir:      Output directory for the figure.
    """
    n_bins = 10
    frac_pos_before, mean_pred_before = calibration_curve(
        labels, probs_before, n_bins=n_bins, strategy="uniform"
    )
    frac_pos_after, mean_pred_after = calibration_curve(
        labels, probs_after, n_bins=n_bins, strategy="uniform"
    )

    ece_before = compute_ece(probs_before, labels, n_bins)
    ece_after  = compute_ece(probs_after,  labels, n_bins)

    fig, ax = plt.subplots(figsize=(5, 5))   # IEEE single column

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration", alpha=0.55)
    ax.plot(mean_pred_before, frac_pos_before,
            "s-", linewidth=2.0, color="#e74c3c", markersize=6,
            label=f"Before scaling (ECE={ece_before:.3f})")
    ax.plot(mean_pred_after,  frac_pos_after,
            "o-", linewidth=2.0, color="#27ae60", markersize=6,
            label=f"After scaling  (ECE={ece_after:.3f})")

    ax.fill_between(mean_pred_before, frac_pos_before, mean_pred_before,
                    alpha=0.08, color="#e74c3c")
    ax.fill_between(mean_pred_after,  frac_pos_after,  mean_pred_after,
                    alpha=0.08, color="#27ae60")

    ax.set_xlabel("Mean Predicted Probability", fontsize=11)
    ax.set_ylabel("Fraction of Positives", fontsize=11)
    ax.set_title("Calibration Reliability Diagram\n"
                 "CIA-FG Before/After Temperature Scaling", fontsize=11)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_path = out_dir / "calibration_curve.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    log.info(f"Saved reliability diagram → {out_path}")

    # Also save PDF for paper
    out_pdf = out_dir / "calibration_curve.pdf"
    fig2, ax2 = plt.subplots(figsize=(3.5, 3.5))
    ax2.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.55)
    ax2.plot(mean_pred_before, frac_pos_before, "s-", linewidth=1.8, color="#e74c3c",
             markersize=4, label=f"Before (ECE={ece_before:.3f})")
    ax2.plot(mean_pred_after,  frac_pos_after,  "o-", linewidth=1.8, color="#27ae60",
             markersize=4, label=f"After  (ECE={ece_after:.3f})")
    ax2.set_xlabel("Mean Predicted Probability", fontsize=9)
    ax2.set_ylabel("Fraction of Positives", fontsize=9)
    ax2.legend(fontsize=7)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    log.info(f"Saved paper-ready PDF → {out_pdf}")


def main() -> None:
    """Run full Phase B temperature scaling pipeline."""
    import pandas as pd

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load val data ──────────────────────────────────────────────────────────
    if VAL_CSV.exists():
        log.info(f"Loading val logits from {VAL_CSV}")
        df     = pd.read_csv(VAL_CSV)
        logits = df["logit"].values.astype(np.float32)
        labels = df["label"].values.astype(np.int32)
        probs_before = sigmoid(logits)
        mode   = "logit"
    elif SCORES_CSV.exists():
        # Fallback: if only scores available, approximate logit via logit transform
        log.warning(f"Logit CSV not found — using score CSV ({SCORES_CSV})")
        log.warning("Results will be approximate (logit-approximated from sigmoid output)")
        df     = pd.read_csv(SCORES_CSV)
        scores = np.clip(df["score"].values.astype(np.float32), 1e-6, 1 - 1e-6)
        logits = np.log(scores / (1 - scores))    # inverse sigmoid → approximate logit
        labels = df["label"].values.astype(np.int32)
        probs_before = scores
        mode   = "approx_logit"
    else:
        log.error(
            f"Neither {VAL_CSV} nor {SCORES_CSV} found.\n"
            "Run the Kaggle notebook 'kaggle_phase8_score_extraction.ipynb' first.\n"
            "CSV must have columns: logit (preferred) or score, and label."
        )
        sys.exit(1)

    log.info(f"Loaded {len(logits):,} val samples | mode={mode}")

    # ── Task 2.1: Find temperature ────────────────────────────────────────────
    log.info("=" * 60)
    log.info("TASK 2.1 — Temperature Scaling")
    log.info("=" * 60)
    T = find_temperature(logits, labels)
    probs_after  = sigmoid(logits / T)

    ece_before = compute_ece(probs_before, labels)
    ece_after  = compute_ece(probs_after,  labels)
    nll_before = binary_cross_entropy(probs_before, labels)
    nll_after  = binary_cross_entropy(probs_after,  labels)

    log.info(f"  Temperature T     : {T:.4f}  (expected 1.8–2.5)")
    log.info(f"  ECE before scaling: {ece_before:.4f}")
    log.info(f"  ECE after  scaling: {ece_after:.4f}")
    log.info(f"  NLL before        : {nll_before:.4f}")
    log.info(f"  NLL after         : {nll_after:.4f}")

    # Save T
    T_path = OUT_DIR / "temperature_T.json"
    with open(T_path, "w") as f:
        json.dump({
            "temperature": round(T, 6),
            "ece_before":  round(ece_before, 6),
            "ece_after":   round(ece_after,  6),
            "nll_before":  round(nll_before, 6),
            "nll_after":   round(nll_after,  6),
            "n_val_samples": len(logits),
            "source_mode": mode,
        }, f, indent=2)
    log.info(f"Saved temperature → {T_path}")

    # ── Task 2.2: Reliability diagram ─────────────────────────────────────────
    log.info("=" * 60)
    log.info("TASK 2.2 — Reliability Diagram")
    log.info("=" * 60)
    generate_reliability_diagram(probs_before, probs_after, labels, OUT_DIR)

    log.info("")
    log.info("╔══════════════════════════════════════════════════╗")
    log.info("║  PHASE B COMPLETE — TEMPERATURE SCALING           ║")
    log.info(f"║  T = {T:.4f}                                    ║")
    log.info(f"║  ECE: {ece_before:.4f} → {ece_after:.4f}  ({ece_before/ece_after:.1f}× better)  ║")
    log.info("╚══════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
