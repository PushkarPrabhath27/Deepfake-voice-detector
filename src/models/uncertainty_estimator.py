"""
Uncertainty Estimator — MC Dropout Inference
==============================================
Wraps a TransformerBranch and performs multiple stochastic forward passes
with dropout active to estimate epistemic uncertainty via Monte Carlo
Dropout (Gal & Ghahramani, 2016).

Author: Pushkal
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.models.transformer_branch import TransformerBranch


class UncertaintyEstimator:
    """Estimate prediction uncertainty via MC Dropout.

    Runs `num_passes` stochastic forward passes with dropout enabled,
    then computes mean prediction and variance (epistemic uncertainty).

    Args:
        branch: TransformerBranch to run MC Dropout on.
        num_passes: Number of stochastic forward passes. Default 30.
    """

    def __init__(self, branch: TransformerBranch, num_passes: int = 30):
        self.branch = branch
        self.num_passes = num_passes

    def estimate(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run MC Dropout inference.

        Args:
            x: Input spectrogram [B, C, F, T].

        Returns:
            Tuple of:
                mean_prob: Mean sigmoid probability [B, 1].
                variance: Variance across passes [B, 1] (epistemic uncertainty).
        """
        # Enable MC Dropout
        self.branch.enable_mc_dropout()

        # Collect predictions from all passes
        all_probs = []

        with torch.no_grad():
            for _ in range(self.num_passes):
                logit = self.branch(x)  # [B, 1]
                prob = torch.sigmoid(logit)  # [B, 1]
                all_probs.append(prob)

        # Stack: [num_passes, B, 1]
        all_probs = torch.stack(all_probs, dim=0)

        # Compute statistics across passes
        mean_prob = all_probs.mean(dim=0)  # [B, 1]
        variance = all_probs.var(dim=0)     # [B, 1]

        # Disable MC Dropout
        self.branch.disable_mc_dropout()

        return mean_prob, variance

    def estimate_with_features(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run MC Dropout with pooled features for codec classifier.

        Args:
            x: Input spectrogram [B, C, F, T].

        Returns:
            Tuple of:
                mean_prob: [B, 1]
                variance: [B, 1]
                pooled_features: [B, d_model] (from last pass, for codec classifier)
        """
        self.branch.enable_mc_dropout()

        all_probs = []
        pooled_features = None

        with torch.no_grad():
            for i in range(self.num_passes):
                logit = self.branch(x)  # [B, 1]
                prob = torch.sigmoid(logit)  # [B, 1]
                all_probs.append(prob)

                # Extract features from the last pass
                if i == self.num_passes - 1:
                    pooled_features = self.branch.forward_features(x)

        all_probs = torch.stack(all_probs, dim=0)
        mean_prob = all_probs.mean(dim=0)
        variance = all_probs.var(dim=0)

        self.branch.disable_mc_dropout()

        return mean_prob, variance, pooled_features
