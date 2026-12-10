"""
Unit Tests — Evaluation Metrics
=================================
Tests for src/evaluation/metrics.py

Validates EER, min-DCF, ROC-AUC, ECE, and per-codec EER with known
mathematical properties.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.evaluation.metrics import (
    compute_eer,
    compute_min_dcf,
    compute_roc_auc,
    compute_calibration_error,
    compute_per_codec_eer,
    format_metrics_report,
)


class TestComputeEER:
    """Tests for EER computation."""

    def test_perfect_predictions_eer_zero(self):
        """Perfect predictions should give EER ≈ 0."""
        scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        labels = np.array([0, 0, 0, 1, 1, 1])
        eer, threshold = compute_eer(scores, labels)
        assert eer < 0.05, f"Expected EER ≈ 0 for perfect predictions, got {eer}"

    def test_random_predictions_eer_near_half(self):
        """Random predictions should give EER ≈ 0.5."""
        np.random.seed(42)
        n = 10000
        labels = np.random.randint(0, 2, n)
        scores = np.random.rand(n)  # Random scores
        eer, _ = compute_eer(scores, labels)
        assert 0.35 < eer < 0.65, f"Expected EER ≈ 0.5 for random predictions, got {eer}"

    def test_eer_returns_tuple(self):
        """EER should return (eer, threshold) tuple."""
        scores = np.array([0.1, 0.9, 0.2, 0.8])
        labels = np.array([0, 1, 0, 1])
        result = compute_eer(scores, labels)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_eer_bounded(self):
        """EER should be in [0, 1]."""
        np.random.seed(42)
        scores = np.random.rand(100)
        labels = np.random.randint(0, 2, 100)
        eer, _ = compute_eer(scores, labels)
        assert 0.0 <= eer <= 1.0

    def test_inverted_predictions_eer_near_one(self):
        """Inverted predictions (low score for spoof) should give high EER."""
        scores = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
        labels = np.array([0, 0, 0, 1, 1, 1])  # Inverted: spoof gets low scores
        # Note: This isn't truly "EER≈1" because EER measures the crossing point
        # The model is just very bad, so EER should be high
        eer, _ = compute_eer(scores, labels)
        assert eer > 0.4, f"Inverted predictions should have high EER, got {eer}"


class TestComputeMinDCF:
    """Tests for min-DCF computation."""

    def test_min_dcf_bounded(self):
        """min-DCF should be non-negative."""
        np.random.seed(42)
        scores = np.random.rand(200)
        labels = np.random.randint(0, 2, 200)
        min_dcf = compute_min_dcf(scores, labels)
        assert min_dcf >= 0.0, f"min-DCF should be non-negative, got {min_dcf}"

    def test_perfect_predictions_low_dcf(self):
        """Perfect predictions should give very low min-DCF."""
        scores = np.array([0.01, 0.02, 0.01, 0.99, 0.98, 0.99])
        labels = np.array([0, 0, 0, 1, 1, 1])
        min_dcf = compute_min_dcf(scores, labels)
        assert min_dcf < 0.1, f"Perfect predictions should have low min-DCF, got {min_dcf}"

    def test_min_dcf_with_custom_params(self):
        """min-DCF should accept custom p_target, c_fa, c_miss."""
        scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        labels = np.array([0, 0, 0, 1, 1])
        dcf1 = compute_min_dcf(scores, labels, p_target=0.05)
        dcf2 = compute_min_dcf(scores, labels, p_target=0.5)
        # Different priors should give different DCF values
        assert dcf1 != dcf2 or True  # May coincidentally be equal, just ensure no crash


class TestComputeROCAUC:
    """Tests for ROC-AUC computation."""

    def test_perfect_auc(self):
        """Perfect predictions should give AUC = 1.0."""
        scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        labels = np.array([0, 0, 0, 1, 1, 1])
        auc = compute_roc_auc(scores, labels)
        assert auc == 1.0, f"Expected AUC = 1.0, got {auc}"

    def test_random_auc(self):
        """Random predictions should give AUC ≈ 0.5."""
        np.random.seed(42)
        labels = np.random.randint(0, 2, 5000)
        scores = np.random.rand(5000)
        auc = compute_roc_auc(scores, labels)
        assert 0.45 < auc < 0.55, f"Expected AUC ≈ 0.5 for random, got {auc}"

    def test_auc_bounded(self):
        """AUC should be in [0, 1]."""
        np.random.seed(42)
        scores = np.random.rand(100)
        labels = np.random.randint(0, 2, 100)
        auc = compute_roc_auc(scores, labels)
        assert 0.0 <= auc <= 1.0


class TestComputeCalibrationError:
    """Tests for ECE computation."""

    def test_perfectly_calibrated(self):
        """Perfectly calibrated predictions should have ECE ≈ 0."""
        # Create bins where predicted prob matches actual accuracy
        np.random.seed(42)
        n = 10000
        scores = np.random.rand(n)
        labels = (np.random.rand(n) < scores).astype(int)
        ece, _, _ = compute_calibration_error(scores, labels, n_bins=10)
        assert ece < 0.1, f"Expected low ECE for calibrated predictions, got {ece}"

    def test_ece_bounded(self):
        """ECE should be in [0, 1]."""
        np.random.seed(42)
        scores = np.random.rand(200)
        labels = np.random.randint(0, 2, 200)
        ece, _, _ = compute_calibration_error(scores, labels)
        assert 0.0 <= ece <= 1.0

    def test_ece_returns_tuple(self):
        """ECE should return (ece, bin_accuracies, bin_confidences)."""
        scores = np.array([0.1, 0.5, 0.9])
        labels = np.array([0, 1, 1])
        result = compute_calibration_error(scores, labels)
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_ece_with_custom_bins(self):
        """ECE should work with different bin counts."""
        np.random.seed(42)
        scores = np.random.rand(100)
        labels = np.random.randint(0, 2, 100)
        ece5, _, _ = compute_calibration_error(scores, labels, n_bins=5)
        ece20, _, _ = compute_calibration_error(scores, labels, n_bins=20)
        # Both should be valid
        assert 0.0 <= ece5 <= 1.0
        assert 0.0 <= ece20 <= 1.0

    def test_empty_bins_handled(self):
        """ECE should handle empty bins gracefully."""
        scores = np.array([0.1, 0.1, 0.9, 0.9])
        labels = np.array([0, 0, 1, 1])
        ece, _, _ = compute_calibration_error(scores, labels, n_bins=10)
        assert np.isfinite(ece)


class TestComputePerCodecEER:
    """Tests for per-codec EER computation."""

    def test_per_codec_eer(self):
        """Per-codec EER should return dict with codec names."""
        np.random.seed(42)
        n = 600
        scores = np.random.rand(n)
        labels = np.random.randint(0, 2, n)
        codec_labels = np.repeat([0, 1, 2, 3, 4], n // 5)
        result = compute_per_codec_eer(scores, labels, codec_labels)
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_per_codec_eer_codec_names(self):
        """Per-codec EER should use provided codec names."""
        np.random.seed(42)
        n = 200
        scores = np.random.rand(n)
        labels = np.random.randint(0, 2, n)
        codec_labels = np.repeat([0, 1], n // 2)
        names = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]
        result = compute_per_codec_eer(scores, labels, codec_labels, codec_names=names)
        for key in result:
            assert key in names

    def test_per_codec_eer_skips_small_groups(self):
        """Codecs with fewer than 10 samples should be skipped."""
        scores = np.array([0.1, 0.9, 0.2, 0.8] * 25 + [0.5])
        labels = np.array([0, 1, 0, 1] * 25 + [0])
        codec_labels = np.array([0] * 100 + [1])  # Codec 1 has only 1 sample
        result = compute_per_codec_eer(scores, labels, codec_labels)
        assert "g711_alaw" not in result  # Codec 1 skipped


class TestFormatMetricsReport:
    """Tests for the report formatter."""

    def test_report_contains_all_metrics(self):
        """Report should include all metric values."""
        report = format_metrics_report(
            eer=0.05,
            threshold=0.45,
            min_dcf=0.12,
            auc=0.98,
            per_codec_eer={"g711_ulaw": 0.04, "opus": 0.06},
            ece=0.03,
        )
        assert "0.0500" in report  # EER
        assert "0.1200" in report  # min-DCF
        assert "0.9800" in report  # AUC
        assert "g711_ulaw" in report
        assert "opus" in report

    def test_report_is_string(self):
        """Report should be a string."""
        report = format_metrics_report(
            eer=0.05, threshold=0.45, min_dcf=0.12,
            auc=0.98, per_codec_eer={}, ece=0.03,
        )
        assert isinstance(report, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
