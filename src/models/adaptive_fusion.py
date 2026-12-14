"""
Adaptive Fusion Layer — CIA-FG Mathematical Heart
====================================================
Combines branch predictions using both uncertainty-based (MC Dropout)
and codec-informed (CIA-FG) weighting to produce the final decision.

This is the novel contribution: Codec-Informed Adaptive Fusion Gating.

Author: Pushkal
"""

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import torch


@dataclass
class FusionOutput:
    """Output from the adaptive fusion layer.

    Attributes:
        fused_probability: Final spoof probability [0, 1].
        fused_uncertainty: Propagated standard deviation (sigma_fused).
        confidence_score: 1 - sigma_fused, clipped to [0, 1].
        branch_weights: Normalized weight per branch (for interpretability).
        codec_probs: Soft codec probabilities [5].
        branch_means: Mean prediction per branch.
        branch_variances: Variance per branch.
    """
    fused_probability: float
    fused_uncertainty: float
    confidence_score: float
    branch_weights: Dict[str, float]
    codec_probs: np.ndarray
    branch_means: Dict[str, float]
    branch_variances: Dict[str, float]


class AdaptiveFusionLayer:
    """Compute adaptive fusion of branch predictions.

    Mathematical specification (CIA-FG):

    Given:
        - Branch predictions: μ_i (mean prob), σ_i² (MC Dropout variance)
        - Codec gate weights: g_i from codec classifier
        - ε for numerical stability: 1e-8

    Compute:
        mc_weight_i = 1 / (σ_i² + ε)                     # Inverse variance
        combined_weight_i = g_i × mc_weight_i              # Product
        normalized_weight_i = combined_weight_i / Σ(combined_weight_j)

        μ_fused = Σ(normalized_weight_i × μ_i)             # Weighted mean

        σ_fused² = Σ(normalized_weight_i² × σ_i²)          # Law of total variance
        σ_fused  = √(σ_fused²)

        confidence = clip(1.0 - σ_fused, 0, 1)

    Args:
        epsilon: Numerical stability constant. Default 1e-8.
    """

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon

    def fuse(
        self,
        branch_means: Dict[str, torch.Tensor],
        branch_variances: Dict[str, torch.Tensor],
        gate_weights: torch.Tensor,
        codec_probs: torch.Tensor,
    ) -> FusionOutput:
        """Perform adaptive fusion.

        Args:
            branch_means: Dict of branch name → mean prediction [1, 1].
                Keys: 'mel', 'cqt', 'phase'.
            branch_variances: Dict of branch name → variance [1, 1].
            gate_weights: Normalized gate weights [1, 3].
                Order: [gate_mel, gate_cqt, gate_phase].
            codec_probs: Soft codec probabilities [1, 5].

        Returns:
            FusionOutput dataclass with all fusion results.
        """
        branch_names = ["mel", "cqt", "phase"]

        # Extract scalar values
        means = {name: branch_means[name].item() for name in branch_names}
        variances = {name: branch_variances[name].item() for name in branch_names}
        gates = {
            name: gate_weights[0, i].item()
            for i, name in enumerate(branch_names)
        }

        # ── Step 1: Compute inverse variance weights ────────────────────
        mc_weights = {
            name: 1.0 / (variances[name] + self.epsilon)
            for name in branch_names
        }

        # ── Step 2: Combined weight = gate × mc_weight ──────────────────
        combined_weights = {
            name: gates[name] * mc_weights[name]
            for name in branch_names
        }

        # ── Step 3: Normalize to sum to 1 ────────────────────────────────
        weight_sum = sum(combined_weights.values()) + self.epsilon
        normalized_weights = {
            name: combined_weights[name] / weight_sum
            for name in branch_names
        }

        # ── Step 4: Fused prediction (weighted mean) ─────────────────────
        fused_prob = sum(
            normalized_weights[name] * means[name]
            for name in branch_names
        )

        # ── Step 5: Propagated uncertainty (law of total variance) ───────
        fused_var = sum(
            normalized_weights[name] ** 2 * variances[name]
            for name in branch_names
        )
        fused_sigma = float(np.sqrt(fused_var))

        # ── Step 6: Confidence score ─────────────────────────────────────
        confidence = float(np.clip(1.0 - fused_sigma, 0.0, 1.0))

        return FusionOutput(
            fused_probability=float(fused_prob),
            fused_uncertainty=fused_sigma,
            confidence_score=confidence,
            branch_weights=normalized_weights,
            codec_probs=codec_probs[0].cpu().numpy() if isinstance(codec_probs, torch.Tensor) else codec_probs,
            branch_means=means,
            branch_variances=variances,
        )

    def fuse_batch(
        self,
        branch_means: Dict[str, torch.Tensor],
        branch_variances: Dict[str, torch.Tensor],
        gate_weights: torch.Tensor,
        codec_probs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized batch fusion (for efficiency).

        Args:
            branch_means: Dict of name → [B, 1] tensors.
            branch_variances: Dict of name → [B, 1] tensors.
            gate_weights: [B, 3] tensor.
            codec_probs: [B, 5] tensor.

        Returns:
            Dict with:
                'fused_prob': [B, 1]
                'fused_sigma': [B, 1]
                'confidence': [B, 1]
                'weights': [B, 3]
        """
        # Stack means and variances: [B, 3]
        means = torch.cat([branch_means["mel"], branch_means["cqt"], branch_means["phase"]], dim=-1)
        vars_ = torch.cat([branch_variances["mel"], branch_variances["cqt"], branch_variances["phase"]], dim=-1)

        # Inverse variance weights: [B, 3]
        mc_weights = 1.0 / (vars_ + self.epsilon)

        # Combined weights: [B, 3]
        combined = gate_weights * mc_weights

        # Normalize: [B, 3]
        normalized = combined / (combined.sum(dim=-1, keepdim=True) + self.epsilon)

        # Fused prediction: [B, 1]
        fused_prob = (normalized * means).sum(dim=-1, keepdim=True)

        # Propagated uncertainty: [B, 1]
        fused_var = (normalized ** 2 * vars_).sum(dim=-1, keepdim=True)
        fused_sigma = torch.sqrt(fused_var)

        # Confidence: [B, 1]
        confidence = torch.clamp(1.0 - fused_sigma, 0.0, 1.0)

        return {
            "fused_prob": fused_prob,
            "fused_sigma": fused_sigma,
            "confidence": confidence,
            "weights": normalized,
        }
