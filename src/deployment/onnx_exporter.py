"""
ONNX Exporter — Model Export for Production
=============================================
Exports the trained DeepFakeDetector model to ONNX format for
deployment. Supports single-branch export and full model export.

Author: Pushkal
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def export_to_onnx(
    model: nn.Module,
    output_path: str = "models/exported/deepfake_detector.onnx",
    opset_version: int = 14,
    device: str = "cpu",
) -> str:
    """Export DeepFakeDetector to ONNX format.

    Exports the training forward path (3 branch logits + codec logits).
    MC Dropout inference is not exported (handled at inference time).

    Args:
        model: Trained DeepFakeDetector model.
        output_path: Output ONNX file path.
        opset_version: ONNX opset version. Default 14.
        device: Device for tracing. Default 'cpu'.

    Returns:
        Path to saved ONNX model.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model = model.to(device)
    model.eval()

    # Dummy inputs matching expected shapes
    dummy_mel = torch.randn(1, 1, 128, 201, device=device)
    dummy_cqt = torch.randn(1, 1, 84, 201, device=device)
    dummy_phase = torch.randn(1, 2, 257, 201, device=device)

    # Create wrapper for clean export
    class OnnxWrapper(nn.Module):
        def __init__(self, detector):
            super().__init__()
            self.detector = detector

        def forward(self, mel, cqt, phase):
            outputs = self.detector.forward_train(mel, cqt, phase)
            return (
                outputs["logit_mel"],
                outputs["logit_cqt"],
                outputs["logit_phase"],
                outputs["codec_logits"],
            )

    wrapper = OnnxWrapper(model)

    torch.onnx.export(
        wrapper,
        (dummy_mel, dummy_cqt, dummy_phase),
        output_path,
        opset_version=opset_version,
        input_names=["mel", "cqt", "phase"],
        output_names=["logit_mel", "logit_cqt", "logit_phase", "codec_logits"],
        dynamic_axes={
            "mel": {0: "batch"},
            "cqt": {0: "batch"},
            "phase": {0: "batch"},
            "logit_mel": {0: "batch"},
            "logit_cqt": {0: "batch"},
            "logit_phase": {0: "batch"},
            "codec_logits": {0: "batch"},
        },
    )

    logger.info("Exported ONNX model to %s", output_path)

    # Verify
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        logger.info("ONNX model validation passed")
    except ImportError:
        logger.warning("onnx package not installed; skipping validation")

    return output_path


def export_branch_to_onnx(
    branch: nn.Module,
    branch_name: str,
    input_channels: int,
    freq_bins: int,
    output_dir: str = "models/exported",
    opset_version: int = 14,
) -> str:
    """Export a single TransformerBranch to ONNX.

    Args:
        branch: TransformerBranch module.
        branch_name: Name for the output file.
        input_channels: Number of input channels.
        freq_bins: Number of frequency bins.
        output_dir: Output directory.
        opset_version: ONNX opset version.

    Returns:
        Path to saved ONNX file.
    """
    os.makedirs(output_dir, exist_ok=True)
    branch.eval()

    dummy = torch.randn(1, input_channels, freq_bins, 201)
    output_path = os.path.join(output_dir, f"{branch_name}.onnx")

    torch.onnx.export(
        branch,
        dummy,
        output_path,
        opset_version=opset_version,
        input_names=["spectrogram"],
        output_names=["logit"],
        dynamic_axes={"spectrogram": {0: "batch"}, "logit": {0: "batch"}},
    )

    logger.info("Exported %s branch to %s", branch_name, output_path)
    return output_path
