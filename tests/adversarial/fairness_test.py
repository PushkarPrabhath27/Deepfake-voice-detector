"""
Adversarial Tests — Fairness Testing
=======================================
Tests for demographic group fairness (Task 7.2).

Verifies that EER does not differ by more than 50% between groups
when stratified by codec type (as a proxy for demographic groups
in the absence of real speaker demographic data).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.evaluation.metrics import compute_eer, compute_per_codec_eer


class TestFairnessCodecGroups:
    """Fairness tests: EER should not vary excessively across codec groups."""

    def test_codec_eer_ratio_within_bounds(self):
        """max(group_EERs) / min(group_EERs) should be < 1.5.

        Uses synthetic predictions to validate the fairness check logic.
        With a trained model, this would use real stratified test data.
        """
        np.random.seed(42)

        # Simulate balanced groups with similar performance
        n_per_group = 200
        all_scores = []
        all_labels = []
        all_codecs = []

        for codec_idx in range(5):
            # Each codec group has slightly different separability
            bonafide_scores = np.random.beta(2, 8, n_per_group // 2)
            spoof_scores = np.random.beta(8, 2, n_per_group // 2)

            scores = np.concatenate([bonafide_scores, spoof_scores])
            labels = np.concatenate([
                np.zeros(n_per_group // 2),
                np.ones(n_per_group // 2),
            ])

            all_scores.append(scores)
            all_labels.append(labels)
            all_codecs.append(np.full(n_per_group, codec_idx))

        all_scores = np.concatenate(all_scores)
        all_labels = np.concatenate(all_labels)
        all_codecs = np.concatenate(all_codecs)

        per_codec_eer = compute_per_codec_eer(all_scores, all_labels, all_codecs)

        assert len(per_codec_eer) > 0, "Per-codec EER should have results"

        eers = list(per_codec_eer.values())
        min_eer = min(eers)
        max_eer = max(eers)

        if min_eer > 0:
            ratio = max_eer / min_eer
            assert ratio < 1.5, (
                f"Fairness violation: EER ratio = {ratio:.2f} > 1.5. "
                f"Per-codec EERs: {per_codec_eer}"
            )

    def test_fairness_with_biased_predictions(self):
        """Deliberately biased predictions should fail the fairness test."""
        np.random.seed(42)
        n_per_group = 200

        all_scores = []
        all_labels = []
        all_codecs = []

        for codec_idx in range(5):
            labels = np.concatenate([
                np.zeros(n_per_group // 2),
                np.ones(n_per_group // 2),
            ])

            if codec_idx == 0:
                # Very good performance for codec 0
                bonafide_scores = np.random.beta(1, 20, n_per_group // 2)
                spoof_scores = np.random.beta(20, 1, n_per_group // 2)
            else:
                # Near-random performance for other codecs
                bonafide_scores = np.random.rand(n_per_group // 2)
                spoof_scores = np.random.rand(n_per_group // 2)

            scores = np.concatenate([bonafide_scores, spoof_scores])

            all_scores.append(scores)
            all_labels.append(labels)
            all_codecs.append(np.full(n_per_group, codec_idx))

        all_scores = np.concatenate(all_scores)
        all_labels = np.concatenate(all_labels)
        all_codecs = np.concatenate(all_codecs)

        per_codec_eer = compute_per_codec_eer(all_scores, all_labels, all_codecs)
        eers = list(per_codec_eer.values())

        if len(eers) >= 2 and min(eers) > 0:
            ratio = max(eers) / min(eers)
            # This SHOULD be biased (ratio > 1.5)
            assert ratio > 1.5, (
                f"Expected biased predictions to have ratio > 1.5, got {ratio:.2f}"
            )

    def test_overall_eer_is_finite(self):
        """Overall EER computation should produce finite values."""
        np.random.seed(42)
        scores = np.random.rand(500)
        labels = np.random.randint(0, 2, 500)
        eer, threshold = compute_eer(scores, labels)
        assert np.isfinite(eer)
        assert np.isfinite(threshold)

    def test_group_eer_on_perfectly_balanced(self):
        """Perfectly balanced groups with same predictions should have equal EER."""
        np.random.seed(42)
        n_per_group = 500

        # All groups get exact same score distribution
        base_bonafide = np.random.beta(2, 8, n_per_group // 2)
        base_spoof = np.random.beta(8, 2, n_per_group // 2)
        base_scores = np.concatenate([base_bonafide, base_spoof])
        base_labels = np.concatenate([
            np.zeros(n_per_group // 2),
            np.ones(n_per_group // 2),
        ])

        all_scores = np.tile(base_scores, 3)
        all_labels = np.tile(base_labels, 3)
        all_codecs = np.concatenate([
            np.zeros(n_per_group),
            np.ones(n_per_group),
            np.full(n_per_group, 2),
        ])

        per_codec_eer = compute_per_codec_eer(all_scores, all_labels, all_codecs)
        eers = list(per_codec_eer.values())

        if len(eers) >= 2:
            for i, eer in enumerate(eers):
                for j, eer2 in enumerate(eers):
                    assert abs(eer - eer2) < 0.01, (
                        f"Identical distributions should have identical EERs: "
                        f"{eers}"
                    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
