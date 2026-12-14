"""
Core Evaluation Metrics
========================
EER, min-DCF, ROC-AUC, per-codec EER, calibration metrics.

Author: Pushkal
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def compute_eer(
    scores: np.ndarray, labels: np.ndarray
) -> Tuple[float, float]:
    """Compute Equal Error Rate and corresponding threshold.

    EER is the point on the DET curve where FAR = FRR.

    Args:
        scores: Predicted spoof probabilities [N].
        labels: Ground truth (0=bonafide, 1=spoof) [N].

    Returns:
        Tuple of (eer, threshold) where eer in [0, 1].
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr

    # Find the threshold where FPR = FNR (or closest)
    abs_diff = np.abs(fpr - fnr)
    idx = np.nanargmin(abs_diff)

    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    threshold = float(thresholds[idx]) if idx < len(thresholds) else 0.5

    return eer, threshold


def compute_min_dcf(
    scores: np.ndarray,
    labels: np.ndarray,
    p_target: float = 0.05,
    c_fa: float = 1.0,
    c_miss: float = 1.0,
) -> float:
    """Compute minimum Detection Cost Function (ASVspoof standard).

    DCF(θ) = C_miss × P_miss(θ) × P_target + C_fa × P_fa(θ) × (1 - P_target)
    min-DCF = min over all thresholds θ

    Args:
        scores: Predicted spoof probabilities.
        labels: Ground truth labels.
        p_target: Prior probability of target. Default 0.05.
        c_fa: Cost of false alarm. Default 1.0.
        c_miss: Cost of miss. Default 1.0.

    Returns:
        Minimum DCF value.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr

    # DCF at each threshold
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)

    # Normalization factor (best default system)
    dcf_norm = min(c_miss * p_target, c_fa * (1 - p_target))

    min_dcf = float(np.min(dcf) / dcf_norm) if dcf_norm > 0 else float(np.min(dcf))

    return min_dcf


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute Area Under the ROC Curve.

    Args:
        scores: Predicted scores.
        labels: Ground truth labels.

    Returns:
        ROC-AUC value in [0, 1].
    """
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def compute_per_codec_eer(
    scores: np.ndarray,
    labels: np.ndarray,
    codec_labels: np.ndarray,
    codec_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute EER per codec type.

    Args:
        scores: Predicted scores [N].
        labels: Ground truth labels [N].
        codec_labels: Codec type indices [N].
        codec_names: Optional codec name mapping.

    Returns:
        Dict mapping codec name/index to EER.
    """
    if codec_names is None:
        codec_names = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]

    results = {}
    unique_codecs = np.unique(codec_labels)

    for codec_id in unique_codecs:
        mask = codec_labels == codec_id
        if mask.sum() < 10:
            continue

        codec_scores = scores[mask]
        codec_labels_masked = labels[mask]

        # Need both classes present
        if len(np.unique(codec_labels_masked)) < 2:
            continue

        eer, _ = compute_eer(codec_scores, codec_labels_masked)
        name = codec_names[int(codec_id)] if int(codec_id) < len(codec_names) else f"codec_{codec_id}"
        results[name] = eer

    return results


def compute_calibration_error(
    scores: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Expected Calibration Error (ECE).

    ECE = Σ (|B_m| / N) × |accuracy(B_m) - confidence(B_m)|

    Args:
        scores: Predicted probabilities.
        labels: Ground truth labels.
        n_bins: Number of calibration bins. Default 10.

    Returns:
        Tuple of (ece, bin_accuracies, bin_confidences).
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_accuracies = np.zeros(n_bins)
    bin_confidences = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (scores > bin_boundaries[i]) & (scores <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_accuracies[i] = labels[mask].mean()
            bin_confidences[i] = scores[mask].mean()
            bin_counts[i] = mask.sum()

    total = bin_counts.sum()
    if total == 0:
        return 0.0, bin_accuracies, bin_confidences

    ece = float(np.sum(bin_counts / total * np.abs(bin_accuracies - bin_confidences)))
    return ece, bin_accuracies, bin_confidences


def format_metrics_report(
    eer: float,
    threshold: float,
    min_dcf: float,
    auc: float,
    per_codec_eer: Dict[str, float],
    ece: float,
) -> str:
    """Format all metrics into a readable report.

    Args:
        eer: Equal Error Rate.
        threshold: EER threshold.
        min_dcf: Minimum DCF.
        auc: ROC-AUC.
        per_codec_eer: Per-codec EER dict.
        ece: Expected Calibration Error.

    Returns:
        Formatted report string.
    """
    lines = [
        "=" * 60,
        "DeepFake Voice Detection — Evaluation Report",
        "=" * 60,
        f"  EER:           {eer:.4f} ({eer*100:.2f}%)",
        f"  EER Threshold: {threshold:.4f}",
        f"  min-DCF:       {min_dcf:.4f}",
        f"  ROC-AUC:       {auc:.4f}",
        f"  ECE:           {ece:.4f}",
        "",
        "Per-Codec EER:",
    ]
    for codec, codec_eer in sorted(per_codec_eer.items()):
        lines.append(f"  {codec:12s}: {codec_eer:.4f} ({codec_eer*100:.2f}%)")
    lines.append("=" * 60)

    return "\n".join(lines)
