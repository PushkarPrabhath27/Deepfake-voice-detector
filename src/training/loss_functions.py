"""
Loss Functions — Multi-Task Training Losses
=============================================
BCE with label smoothing, Focal Loss, and multi-task loss aggregation.

Author: Pushkal
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def bce_label_smoothing(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.1,
) -> torch.Tensor:
    """Binary cross-entropy with label smoothing.

    Smoothed targets: y_smooth = y * (1 - α) + α/2

    Args:
        logits: Raw logits [B, 1].
        targets: Float labels (0 or 1) [B, 1].
        smoothing: Smoothing factor α. Default 0.1.

    Returns:
        Scalar loss.
    """
    targets_smooth = targets * (1 - smoothing) + smoothing / 2.0
    return F.binary_cross_entropy_with_logits(logits, targets_smooth)


class FocalLoss(nn.Module):
    """Focal Loss for hard example mining.

    FL(p) = -α × (1-p)^γ × log(p)

    Focuses training on hard, misclassified examples by down-weighting
    well-classified samples.

    Args:
        alpha: Balancing factor. Default 0.25.
        gamma: Focusing parameter. Default 2.0.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: Raw logits [B, 1].
            targets: Float labels [B, 1].

        Returns:
            Scalar focal loss.
        """
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)

        # p_t = probability of correct class
        p_t = probs * targets + (1 - probs) * (1 - targets)

        # Focal weight
        focal_weight = self.alpha * (1 - p_t) ** self.gamma

        return (focal_weight * bce).mean()


class MultiTaskLoss(nn.Module):
    """Multi-task loss with optional Kendall uncertainty weighting.

    When `use_uncertainty_weighting=True` (default), uses learnable
    log-variance parameters to adaptively weight each task loss:

        L_i_weighted = L_i / (2 × exp(s_i)) + s_i / 2

    where s_i = log(σ_i²) is a learnable parameter per task. This
    automatically down-weights noisier / harder tasks (e.g., phase branch)
    and up-weights cleaner tasks — no manual tuning needed.

    Reference: Kendall, Gal & Cipolla (2018) "Multi-Task Learning Using
    Uncertainty to Weigh Losses for Scene Geometry and Semantics"

    When `use_uncertainty_weighting=False`, falls back to fixed weights.

    Args:
        loss_weights: Dict of fixed weights per loss component (fallback).
        label_smoothing: Label smoothing factor. Default 0.1.
        use_focal: If True, use focal loss instead of BCE. Default False.
        use_uncertainty_weighting: If True, use Kendall learned weights. Default True.
    """

    def __init__(
        self,
        loss_weights: Optional[Dict[str, float]] = None,
        label_smoothing: float = 0.1,
        use_focal: bool = False,
        use_uncertainty_weighting: bool = True,
    ):
        super().__init__()
        self.loss_weights = loss_weights or {
            "mel": 1.0,
            "cqt": 1.0,
            "phase": 1.0,
            "codec": 0.5,
        }
        self.label_smoothing = label_smoothing
        self.use_focal = use_focal
        self.focal_loss = FocalLoss() if use_focal else None
        self.use_uncertainty_weighting = use_uncertainty_weighting

        # Learnable log-variance parameters (Kendall et al., 2018)
        # Initialized to 0.0 → exp(0) = 1.0 → equal weighting at start
        if use_uncertainty_weighting:
            self.log_var_mel = nn.Parameter(torch.zeros(1))
            self.log_var_cqt = nn.Parameter(torch.zeros(1))
            self.log_var_phase = nn.Parameter(torch.zeros(1))
            self.log_var_codec = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        codec_labels: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-task loss.

        Args:
            outputs: Model training outputs dict with keys:
                'logit_mel', 'logit_cqt', 'logit_phase', 'codec_logits'.
            labels: Binary labels [B] (0=real, 1=fake).
            codec_labels: Codec class labels [B] (0-4).

        Returns:
            Dict with 'total', 'mel', 'cqt', 'phase', 'codec' losses.
        """
        # Prepare labels: [B] → [B, 1] float
        labels_float = labels.float().unsqueeze(1)

        # ── Branch losses ────────────────────────────────────────────────
        branch_loss_fn = (
            self.focal_loss if self.use_focal
            else lambda l, t: bce_label_smoothing(l, t, self.label_smoothing)
        )

        loss_mel = branch_loss_fn(outputs["logit_mel"], labels_float)
        loss_cqt = branch_loss_fn(outputs["logit_cqt"], labels_float)
        loss_phase = branch_loss_fn(outputs["logit_phase"], labels_float)

        # ── Codec classifier loss ────────────────────────────────────────
        loss_codec = F.cross_entropy(outputs["codec_logits"], codec_labels)

        # ── Weighted sum ─────────────────────────────────────────────────
        if self.use_uncertainty_weighting:
            # Kendall uncertainty weighting: L_i / (2*exp(s)) + s/2
            total = (
                loss_mel / (2 * torch.exp(self.log_var_mel)) + self.log_var_mel / 2
                + loss_cqt / (2 * torch.exp(self.log_var_cqt)) + self.log_var_cqt / 2
                + loss_phase / (2 * torch.exp(self.log_var_phase)) + self.log_var_phase / 2
                + loss_codec / (2 * torch.exp(self.log_var_codec)) + self.log_var_codec / 2
            )
        else:
            total = (
                self.loss_weights["mel"] * loss_mel
                + self.loss_weights["cqt"] * loss_cqt
                + self.loss_weights["phase"] * loss_phase
                + self.loss_weights["codec"] * loss_codec
            )

        return {
            "total": total,
            "mel": loss_mel,
            "cqt": loss_cqt,
            "phase": loss_phase,
            "codec": loss_codec,
        }

    def get_learned_weights(self) -> Dict[str, float]:
        """Get the current effective weights from learned log-variances.

        Returns:
            Dict mapping task name → effective weight (1 / (2 × exp(s))).
            Lower weight means the model considers that task noisier / harder.
        """
        if not self.use_uncertainty_weighting:
            return self.loss_weights.copy()

        with torch.no_grad():
            return {
                "mel": float(1.0 / (2 * torch.exp(self.log_var_mel))),
                "cqt": float(1.0 / (2 * torch.exp(self.log_var_cqt))),
                "phase": float(1.0 / (2 * torch.exp(self.log_var_phase))),
                "codec": float(1.0 / (2 * torch.exp(self.log_var_codec))),
            }

