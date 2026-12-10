"""
Strike 1 — Val/Test Distribution Gap Diagnosis
================================================
Runs a Kolmogorov-Smirnov test on val vs test score distributions to determine
whether the val/test EER gap is caused by a distributional shift or pure
threshold overfitting.

Input:  Results/phase8outputs/val_logits.csv   (val set scores + labels)
        Results/phase8outputs/test_scores.csv  (test set scores + labels)
Output: Results/phase8outputs/distribution_gap.png  (4-panel diagnostic)
        Results/phase8outputs/ks_test_results.json  (decision + statistics)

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
from scipy import stats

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


def load_scores(path: Path, score_col: str = "score") -> tuple[np.ndarray, np.ndarray]:
    """Load score and label arrays from a CSV file.

    Args:
        path:      Path to CSV with at minimum 'score' and 'label' columns.
        score_col: Name of the score column (default 'score').

    Returns:
        (scores, labels): Float32 and int32 arrays.
    """
    df = pd.read_csv(path)
    return df[score_col].values.astype(np.float32), df["label"].values.astype(np.int32)


def ks_test_summary(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    """
    Run KS tests on real and fake subpopulations separately.

    The KS test checks whether two distributions were drawn from the same
    underlying distribution. A significant p-value (p < 0.05) indicates
    a distributional shift between val and test that temperature scaling
    cannot fix — isotonic regression is needed.

    Args:
        val_scores:  Val set scores [N_val].
        val_labels:  Val set labels [N_val].
        test_scores: Test set scores [N_test].
        test_labels: Test set labels [N_test].

    Returns:
        Dict with ks_stat_real, p_real, ks_stat_fake, p_fake, decision.
    """
    val_real  = val_scores[val_labels == 0]
    val_fake  = val_scores[val_labels == 1]
    test_real = test_scores[test_labels == 0]
    test_fake = test_scores[test_labels == 1]

    ks_real = stats.ks_2samp(val_real, test_real)
    ks_fake = stats.ks_2samp(val_fake, test_fake)

    log.info("=" * 60)
    log.info("KOLMOGOROV-SMIRNOV DISTRIBUTION TEST")
    log.info("=" * 60)
    log.info(f"  Real voices  | KS stat: {ks_real.statistic:.4f} | p-value: {ks_real.pvalue:.6f}")
    log.info(f"  Fake voices  | KS stat: {ks_fake.statistic:.4f} | p-value: {ks_fake.pvalue:.6f}")

    gap_detected = ks_real.pvalue < 0.05 or ks_fake.pvalue < 0.05
    decision = "DISTRIBUTION_GAP_DETECTED" if gap_detected else "NO_DISTRIBUTION_GAP"

    log.info("")
    log.info(f"  Decision: {decision}")
    if gap_detected:
        log.info("  --> Run Strike 2A (5-fold CV threshold) + Strike 2B (isotonic regression)")
    else:
        log.info("  --> Run Strike 2A (5-fold CV threshold) only — isotonic not needed")
    log.info("=" * 60)

    return {
        "ks_stat_real":    float(ks_real.statistic),
        "p_real":          float(ks_real.pvalue),
        "ks_stat_fake":    float(ks_fake.statistic),
        "p_fake":          float(ks_fake.pvalue),
        "gap_detected":    gap_detected,
        "decision":        decision,
        "n_val_real":      int((val_labels == 0).sum()),
        "n_val_fake":      int((val_labels == 1).sum()),
        "n_test_real":     int((test_labels == 0).sum()),
        "n_test_fake":     int((test_labels == 1).sum()),
    }


def plot_distribution_gap(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    ks_results: dict,
    out_dir: Path,
) -> None:
    """
    Generate 4-panel diagnostic figure showing val/test score distributions.

    Args:
        val_scores:  Val set scores.
        val_labels:  Val set labels.
        test_scores: Test set scores.
        test_labels: Test set labels.
        ks_results:  Output from ks_test_summary().
        out_dir:     Output directory.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    BINS = 60
    ALPHA = 0.55

    # Panel 1: Val score distribution
    ax = axes[0, 0]
    ax.hist(val_scores[val_labels == 0], bins=BINS, alpha=ALPHA, color="#3498db", label="Real (bonafide)", density=True)
    ax.hist(val_scores[val_labels == 1], bins=BINS, alpha=ALPHA, color="#e74c3c", label="Fake (spoof)",    density=True)
    ax.set_title("Val Set Score Distribution", fontsize=11)
    ax.set_xlabel("Score"); ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 2: Test score distribution
    ax = axes[0, 1]
    ax.hist(test_scores[test_labels == 0], bins=BINS, alpha=ALPHA, color="#3498db", label="Real (bonafide)", density=True)
    ax.hist(test_scores[test_labels == 1], bins=BINS, alpha=ALPHA, color="#e74c3c", label="Fake (spoof)",    density=True)
    ax.set_title("Test Set Score Distribution", fontsize=11)
    ax.set_xlabel("Score"); ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 3: Real scores — val vs test overlay
    ax = axes[1, 0]
    ax.hist(val_scores[val_labels == 0],   bins=BINS, alpha=0.6, color="#3498db", label=f"Val real (n={ks_results['n_val_real']:,})",  density=True)
    ax.hist(test_scores[test_labels == 0], bins=BINS, alpha=0.6, color="#27ae60", label=f"Test real (n={ks_results['n_test_real']:,})", density=True)
    p_r = ks_results["p_real"]
    ax.set_title(f"Real Voices: Val vs Test\nKS={ks_results['ks_stat_real']:.4f}  p={'<0.0001' if p_r < 0.0001 else f'{p_r:.4f}'}  {'SHIFT' if p_r < 0.05 else 'OK'}", fontsize=10)
    ax.set_xlabel("Score"); ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Panel 4: Fake scores — val vs test overlay
    ax = axes[1, 1]
    ax.hist(val_scores[val_labels == 1],   bins=BINS, alpha=0.6, color="#e74c3c", label=f"Val fake (n={ks_results['n_val_fake']:,})",  density=True)
    ax.hist(test_scores[test_labels == 1], bins=BINS, alpha=0.6, color="#e67e22", label=f"Test fake (n={ks_results['n_test_fake']:,})", density=True)
    p_f = ks_results["p_fake"]
    ax.set_title(f"Fake Voices: Val vs Test\nKS={ks_results['ks_stat_fake']:.4f}  p={'<0.0001' if p_f < 0.0001 else f'{p_f:.4f}'}  {'SHIFT' if p_f < 0.05 else 'OK'}", fontsize=10)
    ax.set_xlabel("Score"); ax.set_ylabel("Density"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    decision = ks_results["decision"]
    color = "#e74c3c" if ks_results["gap_detected"] else "#27ae60"
    fig.suptitle(f"CIA-FG Val/Test Distribution Diagnostic\nDecision: {decision}", fontsize=13, fontweight="bold", color=color)
    plt.tight_layout()

    out_path = out_dir / "distribution_gap.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved diagnostic plot --> {out_path}")


def main() -> None:
    """Run Strike 1: KS distribution gap diagnosis."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VAL_CSV.exists():
        log.error(f"Val CSV not found: {VAL_CSV}\nRun Kaggle score extraction notebook first.")
        sys.exit(1)
    if not TEST_CSV.exists():
        log.error(f"Test CSV not found: {TEST_CSV}\nRun Kaggle score extraction notebook first.")
        sys.exit(1)

    log.info(f"Loading val scores from  {VAL_CSV}")
    val_scores, val_labels = load_scores(VAL_CSV)

    log.info(f"Loading test scores from {TEST_CSV}")
    test_scores, test_labels = load_scores(TEST_CSV)

    log.info(f"Val:  {len(val_scores):,} samples | {(val_labels==1).sum():,} fake | {(val_labels==0).sum():,} real")
    log.info(f"Test: {len(test_scores):,} samples | {(test_labels==1).sum():,} fake | {(test_labels==0).sum():,} real")

    # Quick sanity: median scores
    log.info(f"Val  median scores — real: {np.median(val_scores[val_labels==0]):.4f} | fake: {np.median(val_scores[val_labels==1]):.4f}")
    log.info(f"Test median scores — real: {np.median(test_scores[test_labels==0]):.4f} | fake: {np.median(test_scores[test_labels==1]):.4f}")

    ks_results = ks_test_summary(val_scores, val_labels, test_scores, test_labels)
    plot_distribution_gap(val_scores, val_labels, test_scores, test_labels, ks_results, OUT_DIR)

    out_path = OUT_DIR / "ks_test_results.json"
    with open(out_path, "w") as f:
        json.dump(ks_results, f, indent=2)
    log.info(f"Saved KS results --> {out_path}")


if __name__ == "__main__":
    main()
