"""
Results Visualizer — Paper-Quality Figures
============================================
Generate publication-ready visualizations for ablation studies,
ROC curves, confusion matrices, and calibration plots.

Author: Pushkal
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def plot_roc_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str = "results/figures/roc_curve.png",
    title: str = "ROC Curve — DeepFake Voice Detection",
) -> str:
    """Plot ROC curve with AUC annotation.

    Args:
        scores: Predicted probabilities.
        labels: Ground truth labels.
        save_path: Output file path.
        title: Plot title.

    Returns:
        Path to saved figure.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=14)
    ax.set_ylabel("True Positive Rate", fontsize=14)
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved ROC curve to %s", save_path)
    return save_path


def plot_det_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str = "results/figures/det_curve.png",
) -> str:
    """Plot Detection Error Tradeoff (DET) curve.

    Args:
        scores: Predicted probabilities.
        labels: Ground truth labels.
        save_path: Output file path.

    Returns:
        Path to saved figure.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(fpr * 100, fnr * 100, lw=2, color="blue")
    ax.set_xlabel("False Alarm Rate (%)", fontsize=14)
    ax.set_ylabel("Miss Rate (%)", fontsize=14)
    ax.set_title("DET Curve", fontsize=16, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_calibration_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
    save_path: str = "results/figures/calibration.png",
) -> str:
    """Plot reliability diagram (calibration curve).

    Args:
        scores: Predicted probabilities.
        labels: Ground truth labels.
        n_bins: Number of bins.
        save_path: Output file path.

    Returns:
        Path to saved figure.
    """
    import matplotlib.pyplot as plt
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    from src.evaluation.metrics import compute_calibration_error
    ece, bin_acc, bin_conf = compute_calibration_error(scores, labels, n_bins)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.bar(np.linspace(0.05, 0.95, n_bins), bin_acc, width=0.08, alpha=0.6, label="Accuracy")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability", fontsize=14)
    ax.set_ylabel("Fraction of Positives", fontsize=14)
    ax.set_title(f"Calibration Curve (ECE = {ece:.4f})", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_codec_eer_comparison(
    per_codec_eer: Dict[str, float],
    save_path: str = "results/figures/codec_eer.png",
) -> str:
    """Bar chart comparing EER across codec types.

    Args:
        per_codec_eer: Dict mapping codec name to EER.
        save_path: Output file path.

    Returns:
        Path to saved figure.
    """
    import matplotlib.pyplot as plt
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    names = list(per_codec_eer.keys())
    eers = [per_codec_eer[n] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, eers, color=plt.cm.viridis(np.linspace(0.3, 0.8, len(names))))
    ax.set_ylabel("EER (%)", fontsize=14)
    ax.set_title("Per-Codec EER Comparison", fontsize=16, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    for bar, eer in zip(bars, eers):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{eer:.2f}%", ha="center", fontsize=11)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


def plot_ablation_results(
    results: Dict[str, Dict[str, float]],
    save_path: str = "results/figures/ablation.png",
) -> str:
    """Plot ablation study results as grouped bar chart.

    Args:
        results: Dict mapping ablation config name to metrics dict.
        save_path: Output file path.

    Returns:
        Path to saved figure.
    """
    import matplotlib.pyplot as plt
    import os

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    configs = list(results.keys())
    metrics = ["eer", "min_dcf", "auc"]
    x = np.arange(len(configs))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(metrics):
        vals = [results[c].get(metric, 0) for c in configs]
        ax.bar(x + i * width, vals, width, label=metric.upper())

    ax.set_xticks(x + width)
    ax.set_xticklabels(configs, rotation=30, ha="right")
    ax.set_ylabel("Score", fontsize=14)
    ax.set_title("Ablation Study Results", fontsize=16, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path
