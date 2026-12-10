"""
Evaluate Script — Full Evaluation Pipeline
=============================================
Runs inference on test set with MC Dropout + CIA-FG fusion and reports
all metrics.

Author: Pushkal
"""

import argparse
import json
import logging
import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def evaluate(
    model,
    test_loader: DataLoader,
    device: str = "cuda",
    num_mc_passes: int = 30,
    use_fusion: bool = True,
) -> Dict:
    """Run full evaluation on test set.

    Args:
        model: DeepFakeDetector model (loaded with weights).
        test_loader: Test DataLoader.
        device: Compute device.
        num_mc_passes: MC Dropout passes.
        use_fusion: If True, use full CIA-FG fusion. If False, simple average.

    Returns:
        Dict with all metrics and per-sample results.
    """
    from src.evaluation.metrics import (
        compute_eer,
        compute_min_dcf,
        compute_roc_auc,
        compute_per_codec_eer,
        compute_calibration_error,
        format_metrics_report,
    )

    model = model.to(device)
    model.eval()

    all_scores = []
    all_labels = []
    all_codec_labels = []
    all_confidences = []

    for batch_idx, batch in enumerate(test_loader):
        if batch["mel"].size(0) == 0:
            continue

        mel = batch["mel"].to(device)
        cqt = batch["cqt"].to(device)
        phase = batch["phase"].to(device)
        labels = batch["label"].numpy()
        codec_labels = batch["codec_label"].numpy()

        if use_fusion:
            # Full MC Dropout + CIA-FG per sample
            for i in range(mel.size(0)):
                fusion_output = model.forward_inference(
                    mel[i:i+1], cqt[i:i+1], phase[i:i+1],
                    num_mc_passes=num_mc_passes,
                )
                all_scores.append(fusion_output.fused_probability)
                all_confidences.append(fusion_output.confidence_score)
                all_labels.append(labels[i])
                all_codec_labels.append(codec_labels[i])
        else:
            # Simple average (faster, for quick eval)
            with torch.no_grad():
                outputs = model.forward_train(mel, cqt, phase)
                prob = (
                    torch.sigmoid(outputs["logit_mel"])
                    + torch.sigmoid(outputs["logit_cqt"])
                    + torch.sigmoid(outputs["logit_phase"])
                ) / 3.0

            all_scores.extend(prob.squeeze(-1).cpu().numpy().tolist())
            all_labels.extend(labels.tolist())
            all_codec_labels.extend(codec_labels.tolist())

        if (batch_idx + 1) % 50 == 0:
            logger.info("Evaluated %d/%d batches", batch_idx + 1, len(test_loader))

    scores = np.array(all_scores)
    labels = np.array(all_labels)
    codec_labels = np.array(all_codec_labels)

    # ── Compute metrics ──────────────────────────────────────────────────
    eer, threshold = compute_eer(scores, labels)
    min_dcf = compute_min_dcf(scores, labels)
    auc = compute_roc_auc(scores, labels)
    per_codec_eer = compute_per_codec_eer(scores, labels, codec_labels)
    ece, _, _ = compute_calibration_error(scores, labels)

    report = format_metrics_report(eer, threshold, min_dcf, auc, per_codec_eer, ece)
    logger.info("\n%s", report)

    return {
        "eer": eer,
        "threshold": threshold,
        "min_dcf": min_dcf,
        "auc": auc,
        "per_codec_eer": per_codec_eer,
        "ece": ece,
        "scores": scores.tolist(),
        "labels": labels.tolist(),
    }


class BiasEvaluator:
    """Evaluate model fairness across demographic and codec groups.

    Tests for differential performance across:
    - Speaker gender (if metadata available)
    - Codec types
    - Attack types

    Args:
        threshold: Decision threshold for binary predictions.
    """

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate_codec_bias(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        codec_labels: np.ndarray,
    ) -> Dict:
        """Check for bias across codec types."""
        from src.evaluation.metrics import compute_eer

        results = {}
        codec_names = ["g711_ulaw", "g711_alaw", "amr_nb", "opus", "gsm"]

        for codec_id in range(5):
            mask = codec_labels == codec_id
            if mask.sum() < 20:
                continue

            sub_scores = scores[mask]
            sub_labels = labels[mask]

            if len(np.unique(sub_labels)) < 2:
                continue

            eer, _ = compute_eer(sub_scores, sub_labels)
            preds = (sub_scores > self.threshold).astype(int)
            accuracy = (preds == sub_labels).mean()

            results[codec_names[codec_id]] = {
                "eer": eer,
                "accuracy": float(accuracy),
                "n_samples": int(mask.sum()),
            }

        # Compute disparity
        if results:
            eers = [v["eer"] for v in results.values()]
            results["max_eer_disparity"] = max(eers) - min(eers)

        return results


def main():
    """CLI entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate DeepFake Voice Detector")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test-manifest", type=str, required=True, help="Path to test manifest")
    parser.add_argument("--output", type=str, default="results/eval_results.json", help="Output path")
    parser.add_argument("--mc-passes", type=int, default=30, help="MC Dropout passes")
    parser.add_argument("--no-fusion", action="store_true", help="Skip CIA-FG, use simple average")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    args = parser.parse_args()

    # Defer model loading to runtime (requires config)
    logger.info("Evaluation CLI ready. Load model and data in Kaggle notebook.")
    logger.info("Use evaluate() function directly in notebook for full pipeline.")


if __name__ == "__main__":
    main()
