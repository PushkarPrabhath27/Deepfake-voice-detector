"""
Strike 2A — Robust 5-Fold Cross-Validated Threshold Calibration
================================================================
Replaces single-val-split threshold selection with 5-fold CV threshold selection.
The median threshold across 5 folds is robust to val-specific noise — it answers
"what threshold generalizes?" not "what threshold is perfect on THIS val set?"

INVIOLABLE RULE: Never use a threshold from a single val split in production.
AUC = 0.9479 throughout all attempts. The entire EER problem is threshold noise.

Input:  Results/phase8outputs/val_logits.csv   (val set scores + labels)
        Results/phase8outputs/test_scores.csv  (test set scores + labels)
Output: Results/phase8outputs/robust_threshold.json
        Results/phase8outputs/threshold_sweep_final.png

Author: CIA-FG Engineering
"""
from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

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

# Historical reference points
PHASE3_THRESH = 0.46
PHASE5_THRESH = 0.546
PHASE8A_THRESH = 0.360


def compute_eer_and_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """
    Compute true EER and its associated threshold using ROC interpolation.

    Args:
        scores: Detection score array [N].
        labels: Binary label array [N] (1=fake, 0=real).

    Returns:
        (eer_pct, threshold): EER as percentage and the decision threshold.
    """
    fpr, tpr, thrs = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx]) * 100.0, float(thrs[idx])


def compute_eer_at_threshold(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> tuple[float, float, float]:
    """
    Compute FAR, FRR, and their mean (EER at a fixed threshold).

    Args:
        scores:    Detection score array.
        labels:    Binary label array.
        threshold: Fixed decision threshold.

    Returns:
        (far_pct, frr_pct, eer_pct): All as percentages.
    """
    preds = (scores >= threshold).astype(int)
    far = float(preds[labels == 0].mean()) * 100.0
    frr = float((1 - preds[labels == 1]).mean()) * 100.0
    return far, frr, (far + frr) / 2.0


def find_eer_threshold_sweep(
    scores: np.ndarray,
    labels: np.ndarray,
    lo: float = 0.25,
    hi: float = 0.75,
    step: float = 0.001,
) -> tuple[float, float]:
    """
    Sweep threshold and find the value minimizing |FAR - FRR|.

    Uses linear interpolation near the crossing point for sub-step precision.

    Args:
        scores: Score array.
        labels: Label array.
        lo:     Lower bound for sweep.
        hi:     Upper bound for sweep.
        step:   Step size.

    Returns:
        (optimal_threshold, eer_at_threshold)
    """
    thresholds = np.arange(lo, hi + step, step)
    fars = np.array([(scores[labels == 0] >= t).mean() for t in thresholds], dtype=np.float32)
    frrs = np.array([(scores[labels == 1] < t).mean()  for t in thresholds], dtype=np.float32)
    gaps = np.abs(fars - frrs)
    idx  = int(np.argmin(gaps))

    # Linear interpolation for sub-step precision
    if 0 < idx < len(thresholds) - 1:
        t1, t2 = float(thresholds[idx - 1]), float(thresholds[idx + 1])
        g1, g2 = float(gaps[idx - 1]),       float(gaps[idx + 1])
        if g1 + g2 > 0:
            opt_t = t1 + (t2 - t1) * g1 / (g1 + g2)
        else:
            opt_t = float(thresholds[idx])
    else:
        opt_t = float(thresholds[idx])

    _, _, eer = compute_eer_at_threshold(scores, labels, opt_t)
    return opt_t, eer


def run_5fold_cv_threshold(
    val_scores: np.ndarray, val_labels: np.ndarray
) -> tuple[float, float, list[float]]:
    """
    5-fold cross-validated threshold selection.

    Finds the EER threshold on 4 folds, evaluates on the 5th.
    Returns the median threshold — robust to val-specific outliers.

    Args:
        val_scores: Val set scores [N_val].
        val_labels: Val set labels [N_val].

    Returns:
        (production_threshold, threshold_std, fold_thresholds)
    """
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_thresholds = []
    fold_eers       = []

    log.info("5-fold CV threshold selection:")
    log.info(f"  {'Fold':4s}  {'Threshold':>10s}  {'Fold EER':>9s}")
    log.info(f"  {'-'*4}  {'-'*10}  {'-'*9}")

    for fold, (train_idx, eval_idx) in enumerate(kf.split(val_scores, val_labels), 1):
        t_train = val_scores[train_idx]
        l_train = val_labels[train_idx]
        t_eval  = val_scores[eval_idx]
        l_eval  = val_labels[eval_idx]

        # Find threshold on the 4 train folds
        opt_t, _ = find_eer_threshold_sweep(t_train, l_train)
        fold_thresholds.append(opt_t)

        # Evaluate on the held-out fold
        _, _, eer_eval = compute_eer_at_threshold(t_eval, l_eval, opt_t)
        fold_eers.append(eer_eval)
        log.info(f"  {fold:4d}  {opt_t:>10.4f}  {eer_eval:>8.2f}%")

    production_threshold = float(np.median(fold_thresholds))
    threshold_std        = float(np.std(fold_thresholds))

    log.info("")
    log.info(f"  Fold thresholds : {[round(t, 4) for t in fold_thresholds]}")
    log.info(f"  Median (prod)   : {production_threshold:.4f}")
    log.info(f"  Std dev         : {threshold_std:.4f}")

    if threshold_std > 0.04:
        log.warning(
            f"  Threshold std {threshold_std:.4f} > 0.04 — high variance. "
            "Val set may be too noisy. Production threshold may not generalize well."
        )
    else:
        log.info("  Threshold is stable (std < 0.04). Safe to use in production.")

    return production_threshold, threshold_std, fold_thresholds


def plot_threshold_sweep_final(
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    production_threshold: float,
    out_dir: Path,
) -> None:
    """
    Plot comprehensive threshold sweep showing all historical thresholds.

    Args:
        test_scores:          Test set scores.
        test_labels:          Test set labels.
        production_threshold: CV-calibrated production threshold.
        out_dir:              Output directory.
    """
    thresholds = np.arange(0.25, 0.75, 0.005)
    eers_test  = np.array([
        compute_eer_at_threshold(test_scores, test_labels, t)[2]
        for t in thresholds
    ])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, eers_test, color="#2c3e50", linewidth=2.0, label="Test EER vs threshold")

    references = [
        (PHASE3_THRESH,      "#27ae60", "--",  "Phase 3 (0.460)"),
        (PHASE5_THRESH,      "#e67e22", "-.",  "Phase 5 (0.546)"),
        (PHASE8A_THRESH,     "#9b59b6", ":",   "Phase 8A sweep (0.360)"),
        (production_threshold, "#e74c3c", "-",  f"5-fold CV optimal ({production_threshold:.3f})"),
    ]
    for thresh, color, ls, label in references:
        _, _, eer_at = compute_eer_at_threshold(test_scores, test_labels, thresh)
        ax.axvline(thresh, color=color, linestyle=ls, linewidth=1.8,
                   label=f"{label}  EER={eer_at:.2f}%")

    ax.axhline(8.0, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.6, label="8% EER target")
    ax.set_xlabel("Decision Threshold", fontsize=12)
    ax.set_ylabel("Test EER (%)", fontsize=12)
    ax.set_title("Threshold Sweep — Strike 2A (5-Fold CV Calibration)\nAll historical thresholds compared", fontsize=12)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_path = out_dir / "threshold_sweep_final.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved threshold sweep --> {out_path}")


def main() -> None:
    """Run Strike 2A: Robust 5-fold CV threshold calibration."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in [VAL_CSV, TEST_CSV]:
        if not path.exists():
            log.error(f"Required file not found: {path}")
            sys.exit(1)

    log.info(f"Loading val scores  from {VAL_CSV}")
    df_val     = pd.read_csv(VAL_CSV)
    val_scores = df_val["score"].values.astype(np.float32)
    val_labels = df_val["label"].values.astype(np.int32)

    log.info(f"Loading test scores from {TEST_CSV}")
    df_test     = pd.read_csv(TEST_CSV)
    test_scores = df_test["score"].values.astype(np.float32)
    test_labels = df_test["label"].values.astype(np.int32)

    val_auc  = roc_auc_score(val_labels, val_scores)
    test_auc = roc_auc_score(test_labels, test_scores)
    log.info(f"Val  AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f}")
    log.info(f"AUC gap: {abs(val_auc - test_auc):.4f} (< 0.01 = stable ranking)")

    # ── 5-fold CV threshold ────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("TASK 2A — 5-FOLD CV THRESHOLD CALIBRATION")
    log.info("=" * 60)
    production_threshold, threshold_std, fold_thresholds = run_5fold_cv_threshold(
        val_scores, val_labels
    )

    # ── Apply to test set ──────────────────────────────────────────────────────
    log.info("")
    log.info("Applying robust threshold to test set:")
    far_p3, frr_p3, eer_p3     = compute_eer_at_threshold(test_scores, test_labels, PHASE3_THRESH)
    far_p5, frr_p5, eer_p5     = compute_eer_at_threshold(test_scores, test_labels, PHASE5_THRESH)
    far_p8, frr_p8, eer_p8     = compute_eer_at_threshold(test_scores, test_labels, PHASE8A_THRESH)
    far_cv, frr_cv, eer_cv     = compute_eer_at_threshold(test_scores, test_labels, production_threshold)
    eer_true, thresh_true      = compute_eer_and_threshold(test_scores, test_labels)

    log.info("")
    log.info("=" * 60)
    log.info("THRESHOLD COMPARISON — ALL STRATEGIES ON TEST SET")
    log.info("=" * 60)
    log.info(f"  {'Strategy':<30s}  {'Threshold':>10s}  {'EER':>7s}  {'FAR':>7s}  {'FRR':>7s}")
    log.info(f"  {'-'*30}  {'-'*10}  {'-'*7}  {'-'*7}  {'-'*7}")
    log.info(f"  {'Phase 3 global':<30s}  {PHASE3_THRESH:>10.3f}  {eer_p3:>6.2f}%  {far_p3:>6.2f}%  {frr_p3:>6.2f}%")
    log.info(f"  {'Phase 5 per-codec':<30s}  {PHASE5_THRESH:>10.3f}  {eer_p5:>6.2f}%  {far_p5:>6.2f}%  {frr_p5:>6.2f}%")
    log.info(f"  {'Phase 8A sweep':<30s}  {PHASE8A_THRESH:>10.3f}  {eer_p8:>6.2f}%  {far_p8:>6.2f}%  {frr_p8:>6.2f}%")
    log.info(f"  {'Strike 2A (5-fold CV)':<30s}  {production_threshold:>10.3f}  {eer_cv:>6.2f}%  {far_cv:>6.2f}%  {frr_cv:>6.2f}%")
    log.info(f"  {'True EER (ROC optimal)':<30s}  {thresh_true:>10.3f}  {eer_true:>6.2f}%  {'—':>7s}  {'—':>7s}")
    log.info("=" * 60)

    target_hit = eer_cv <= 8.0
    log.info(f"  Target EER <= 8.0%: {'ACHIEVED' if target_hit else f'NOT YET — gap = {eer_cv - 8.0:+.2f}pp'}")
    if not target_hit:
        log.info("  --> Run Strike 2B (isotonic regression) if KS test detected distribution gap")
        log.info("  --> Otherwise proceed to Strike 3A (FocalLoss fine-tune)")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_threshold_sweep_final(test_scores, test_labels, production_threshold, OUT_DIR)

    # ── Save results ──────────────────────────────────────────────────────────
    result = {
        "production_threshold": round(production_threshold, 4),
        "threshold_std":        round(threshold_std, 4),
        "fold_thresholds":      [round(t, 4) for t in fold_thresholds],
        "test_eer_cv":          round(eer_cv, 4),
        "test_far_cv":          round(far_cv, 4),
        "test_frr_cv":          round(frr_cv, 4),
        "test_eer_phase3":      round(eer_p3, 4),
        "test_eer_phase5":      round(eer_p5, 4),
        "test_eer_phase8a":     round(eer_p8, 4),
        "test_eer_true":        round(eer_true, 4),
        "test_auc":             round(float(test_auc), 4),
        "val_auc":              round(float(val_auc), 4),
        "target_achieved":      bool(target_hit),
    }
    out_path = OUT_DIR / "robust_threshold.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"Saved robust threshold --> {out_path}")


if __name__ == "__main__":
    main()
