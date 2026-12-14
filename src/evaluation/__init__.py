"""Evaluation subpackage — Core metrics and evaluation pipeline."""

from src.evaluation.metrics import (
    compute_eer,
    compute_min_dcf,
    compute_roc_auc,
    compute_per_codec_eer,
    compute_calibration_error,
    format_metrics_report,
)

__all__ = [
    "compute_eer",
    "compute_min_dcf",
    "compute_roc_auc",
    "compute_per_codec_eer",
    "compute_calibration_error",
    "format_metrics_report",
]
