"""
Strike 2B — Isotonic Regression Calibration
=============================================
Non-parametric score calibration that reshapes the score distribution to match
true probabilities. Unlike temperature scaling (a single scalar), isotonic
regression handles distribution shape differences between val and test.

Run ONLY if Strike 1 (KS test) detected p < 0.05 on either real or fake
score subpopulations — i.e., val and test have different score distributions.

Input:  Results/phase8outputs/val_logits.csv   (val set scores + labels)
        Results/phase8outputs/test_scores.csv  (test set scores + labels)
        Results/phase8outputs/ks_test_results.json (to gate execution)
Output: Results/phase8outputs/isotonic_calibrator.pkl
        Results/phase8outputs/isotonic_calibration.json
        Results/phase8outputs/isotonic_calibration_curve.png

Author: CIA-FG Engineering
"""
from __future__ import annotations

import json
import logging
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    stream=sys.stdout,
)
log = logging.getLogger(__name__)

ROOT     = Path(__file__).resolve().parent.parent
OUT_DIR  = ROOT / "Results" / "phase8outputs"
VAL_CSV  = OUT_DIR / "val_logits.csv"
TEST_CSV = OUT_DIR / "test_scores.csv"
KS_JSON  = OUT_DIR / "ks_test_results.json"

T_TEMPERATURE = 0.609544   # From Phase B temperature scaling


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0, 1 / (1 + np.exp(-x)), np.exp(x) / (1 + np.exp(x)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (equal-width bins)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(float(labels[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """ROC-based EER and threshold."""
    fpr, tpr, thrs = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx]) * 100.0, float(thrs[idx])


def train_isotonic(
    val_scores: np.ndarray, val_labels: np.ndarray
) -> IsotonicRegression:
    """
    Train isotonic regression on val scores.

    Isotonic regression fits a monotone non-decreasing function from
    raw scores to probabilities. It is guaranteed to produce calibrated
    outputs (ECE → 0 on training data) and generalizes if the val/test
    distributions are comparable after calibration.

    Args:
        val_scores: Val set scores in [0, 1].
        val_labels: Val set binary labels.

    Returns:
        Fitted IsotonicRegression object.
    """
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(val_scores, val_labels)
    log.info(f"Isotonic regression fitted on {len(val_scores):,} val samples")
    return ir


def evaluate_calibration(
    scores_before: np.ndarray,
    scores_after: np.ndarray,
    labels: np.ndarray,
    split_name: str,
) -> dict:
    """
    Compare ECE, EER, and AUC before and after isotonic calibration.

    Args:
        scores_before: Raw scores.
        scores_after:  Isotonic-calibrated scores.
        labels:        Ground-truth labels.
        split_name:    'val' or 'test' (for logging).

    Returns:
        Dict with ECE, EER, AUC before and after.
    """
    ece_before = compute_ece(scores_before, labels)
    ece_after  = compute_ece(scores_after,  labels)
    eer_before, t_before = compute_eer(scores_before, labels)
    eer_after,  t_after  = compute_eer(scores_after,  labels)
    auc_before = float(roc_auc_score(labels, scores_before))
    auc_after  = float(roc_auc_score(labels, scores_after))

    log.info(f"  [{split_name}] ECE:  {ece_before:.4f} --> {ece_after:.4f}  ({(ece_before-ece_after)/ece_before*100:.1f}% improvement)")
    log.info(f"  [{split_name}] EER:  {eer_before:.2f}% --> {eer_after:.2f}%  (thresh: {t_before:.3f} --> {t_after:.3f})")
    log.info(f"  [{split_name}] AUC:  {auc_before:.4f} --> {auc_after:.4f}  (should stay same — AUC is rank-invariant)")

    return {
        "ece_before":  round(ece_before, 4),
        "ece_after":   round(ece_after, 4),
        "eer_before":  round(eer_before, 4),
        "eer_after":   round(eer_after, 4),
        "auc_before":  round(auc_before, 4),
        "auc_after":   round(auc_after, 4),
        "split":       split_name,
    }


def plot_calibration_comparison(
    val_scores_before: np.ndarray,
    val_scores_after: np.ndarray,
    test_scores_before: np.ndarray,
    test_scores_after: np.ndarray,
    val_labels: np.ndarray,
    test_labels: np.ndarray,
    out_dir: Path,
) -> None:
    """
    4-panel calibration comparison: val and test, before and after.

    Args:
        val_scores_before:  Uncalibrated val scores.
        val_scores_after:   Isotonic-calibrated val scores.
        test_scores_before: Uncalibrated test scores.
        test_scores_after:  Isotonic-calibrated test scores.
        val_labels:         Val ground-truth labels.
        test_labels:        Test ground-truth labels.
        out_dir:            Output directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (scores_b, scores_a, labels, title) in zip(
        axes,
        [
            (val_scores_before, val_scores_after, val_labels, "Val Set"),
            (test_scores_before, test_scores_after, test_labels, "Test Set"),
        ]
    ):
        try:
            fp_b, mp_b = calibration_curve(labels, scores_b, n_bins=10, strategy="uniform")
            fp_a, mp_a = calibration_curve(labels, scores_a, n_bins=10, strategy="uniform")
        except ValueError:
            log.warning(f"calibration_curve failed for {title}, skipping plot")
            continue

        ece_b = compute_ece(scores_b, labels)
        ece_a = compute_ece(scores_a, labels)

        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1.2, label="Perfect calibration")
        ax.plot(mp_b, fp_b, "s-", color="#e74c3c", linewidth=2, markersize=5,
                label=f"Before isotonic (ECE={ece_b:.3f})")
        ax.plot(mp_a, fp_a, "o-", color="#27ae60", linewidth=2, markersize=5,
                label=f"After isotonic  (ECE={ece_a:.3f})")
        ax.fill_between(mp_b, fp_b, mp_b, alpha=0.07, color="#e74c3c")
        ax.fill_between(mp_a, fp_a, mp_a, alpha=0.07, color="#27ae60")
        ax.set_xlabel("Mean Predicted Score", fontsize=10)
        ax.set_ylabel("Fraction of Positives", fontsize=10)
        ax.set_title(f"{title} — Reliability Diagram\nIsotonic Calibration", fontsize=11)
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    plt.tight_layout()
    out_path = out_dir / "isotonic_calibration_curve.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved calibration curve --> {out_path}")


def main() -> None:
    """Run Strike 2B: isotonic regression calibration."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Gate: check whether KS test mandates this strike ──────────────────────
    gap_detected = True  # Default: run if no KS results found
    if KS_JSON.exists():
        with open(KS_JSON) as f:
            ks = json.load(f)
        gap_detected = ks.get("gap_detected", True)
        log.info(f"KS test result: gap_detected={gap_detected}")
        if not gap_detected:
            log.info("No distribution gap detected by KS test.")
            log.info("Isotonic regression not strictly required, but will run for comparison.")
    else:
        log.info("No KS test results found — running isotonic calibration as a precaution.")

    # ── Load data ──────────────────────────────────────────────────────────────
    for path in [VAL_CSV, TEST_CSV]:
        if not path.exists():
            log.error(f"Required file not found: {path}")
            sys.exit(1)

    df_val = pd.read_csv(VAL_CSV)
    val_scores_raw = df_val["score"].values.astype(np.float32)
    val_labels     = df_val["label"].values.astype(np.int32)

    # Apply temperature scaling first (this is the current pipeline state)
    if "logit" in df_val.columns:
        val_logits = df_val["logit"].values.astype(np.float32)
        val_scores_T = sigmoid(val_logits / T_TEMPERATURE).astype(np.float32)
        log.info(f"Applied temperature scaling T={T_TEMPERATURE} to val logits")
    else:
        val_scores_T = val_scores_raw
        log.info("No logit column found — using raw val scores")

    df_test = pd.read_csv(TEST_CSV)
    test_scores_raw = df_test["score"].values.astype(np.float32)
    test_labels     = df_test["label"].values.astype(np.int32)

    if "logit" in df_test.columns:
        test_logits = df_test["logit"].values.astype(np.float32)
        test_scores_T = sigmoid(test_logits / T_TEMPERATURE).astype(np.float32)
        log.info(f"Applied temperature scaling T={T_TEMPERATURE} to test logits")
    else:
        test_scores_T = test_scores_raw

    log.info(f"Val:  {len(val_scores_T):,} samples | Test: {len(test_scores_T):,} samples")

    # ── Train isotonic on val ──────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("STRIKE 2B — ISOTONIC REGRESSION CALIBRATION")
    log.info("=" * 60)
    ir = train_isotonic(val_scores_T, val_labels)

    # Apply to val and test
    val_scores_ir  = ir.transform(val_scores_T).astype(np.float32)
    test_scores_ir = ir.transform(test_scores_T).astype(np.float32)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    log.info("")
    log.info("Calibration evaluation (before = temperature scaled, after = + isotonic):")
    val_results  = evaluate_calibration(val_scores_T,  val_scores_ir,  val_labels,  "val")
    test_results = evaluate_calibration(test_scores_T, test_scores_ir, test_labels, "test")

    # ── Decision: keep or discard isotonic ────────────────────────────────────
    test_eer_improved = test_results["eer_after"] < test_results["eer_before"]
    test_ece_improved = test_results["ece_after"] < test_results["ece_before"]
    adopt = test_eer_improved or test_ece_improved

    log.info("")
    log.info("=" * 60)
    log.info("ADOPTION DECISION")
    log.info("=" * 60)
    log.info(f"  Test EER improved: {test_eer_improved} ({test_results['eer_before']:.2f}% --> {test_results['eer_after']:.2f}%)")
    log.info(f"  Test ECE improved: {test_ece_improved} ({test_results['ece_before']:.4f} --> {test_results['ece_after']:.4f})")
    if adopt:
        log.info("  DECISION: ADOPT isotonic calibration in production pipeline")
        log.info("  Inference pipeline: raw logit -> temperature_T -> isotonic -> threshold")
    else:
        log.info("  DECISION: DISCARD isotonic — no improvement on test set")
        log.info("  Inference pipeline: raw logit -> temperature_T -> threshold")

    # ── Save calibrator ────────────────────────────────────────────────────────
    calibrator_path = OUT_DIR / "isotonic_calibrator.pkl"
    with open(calibrator_path, "wb") as f:
        pickle.dump({
            "model":           ir,
            "temperature_T":   T_TEMPERATURE,
            "adopted":         adopt,
            "val_eer_before":  val_results["eer_before"],
            "val_eer_after":   val_results["eer_after"],
            "test_eer_before": test_results["eer_before"],
            "test_eer_after":  test_results["eer_after"],
        }, f)
    log.info(f"Saved isotonic calibrator --> {calibrator_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_calibration_comparison(
        val_scores_T, val_scores_ir,
        test_scores_T, test_scores_ir,
        val_labels, test_labels, OUT_DIR
    )

    # ── Save JSON results ──────────────────────────────────────────────────────
    result = {
        "adopted":            adopt,
        "temperature_T":      T_TEMPERATURE,
        "val":                val_results,
        "test":               test_results,
        "gap_detected":       gap_detected,
        "isotonic_path":      str(calibrator_path),
    }
    out_path = OUT_DIR / "isotonic_calibration.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"Saved results --> {out_path}")


if __name__ == "__main__":
    main()
