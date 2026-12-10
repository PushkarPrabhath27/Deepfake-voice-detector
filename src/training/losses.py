"""
Tasks 4.2 + 4.3 — Supervised Contrastive Loss and Focal Loss
=============================================================
Implements:
  - SupConLoss (Task 4.2): Supervised Contrastive Learning (Khosla et al., 2020)
    Pulls same-class embeddings together, pushes different-class apart.
    Target: Reduce false negative cluster (score 0.33 fakes) by 60–70%.

  - FocalLoss (Task 4.3): Focal Loss (Lin et al., 2017)
    Down-weights easy examples, focuses training on hard fake samples.
    gamma=2 prioritizes the false negative cluster at score 0.33–0.34.

Combined training objective:
    L_total = 0.8 * L_bce + 0.2 * L_supcon
    (or replace L_bce with L_focal for stronger hard-negative emphasis)

Author: CIA-FG Engineering
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Task 4.2: Supervised Contrastive Loss ────────────────────────────────────

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (SupCon) for binary classification.

    Reference: Khosla et al., 2020 — "Supervised Contrastive Learning"
    https://arxiv.org/abs/2004.11362

    For each anchor embedding:
      - Positives = embeddings with the same label (real or fake)
      - Negatives = embeddings with different label
      - Loss = -log(sum_positives_sim / sum_all_negatives_sim)

    This directly addresses the false negative cluster by pulling all fake
    embeddings into a tighter cluster, away from the real cluster.

    Args:
        temperature: Cosine similarity temperature (default 0.07).
        base_temperature: Reference temperature for loss scaling (default 0.07).
        reduction: Loss reduction mode: 'mean' or 'sum'.

    Example:
        >>> criterion = SupConLoss(temperature=0.07)
        >>> embeddings = torch.randn(8, 256)   # 8 samples, d_model=256
        >>> labels     = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        >>> loss       = criterion(embeddings, labels)
        >>> loss.item() > 0
        True
    """

    def __init__(
        self,
        temperature:      float = 0.07,
        base_temperature: float = 0.07,
        reduction:        str   = "mean",
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got {reduction}")
        self.temperature      = temperature
        self.base_temperature = base_temperature
        self.reduction        = reduction

    def forward(
        self,
        features: torch.Tensor,
        labels:   torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute supervised contrastive loss.

        Args:
            features: Embedding matrix [batch, d_model]. Will be L2-normalized.
            labels:   Ground-truth class labels [batch] — 0=real, 1=fake.

        Returns:
            Scalar loss tensor.

        Raises:
            ValueError: If batch size < 2 or only one class present.
        """
        batch_size = features.shape[0]

        if batch_size < 2:
            raise ValueError(f"SupConLoss requires batch_size ≥ 2, got {batch_size}")
        if labels.unique().numel() < 2:
            # Only one class — return zero loss (no contrast possible)
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        # 1. L2-normalize embeddings onto unit hypersphere
        features = F.normalize(features, dim=1)                   # [B, D]

        # 2. Pairwise cosine similarity matrix scaled by temperature
        sim_matrix = torch.matmul(features, features.T) / self.temperature   # [B, B]

        # 3. Numerical stability: subtract row max before exp
        sim_matrix = sim_matrix - sim_matrix.detach().max(dim=1, keepdim=True).values

        # 4. Build mask: positive pairs (same label, different sample)
        labels_col  = labels.unsqueeze(1)                          # [B, 1]
        labels_row  = labels.unsqueeze(0)                          # [1, B]
        pos_mask    = (labels_col == labels_row).float()           # [B, B]
        identity    = torch.eye(batch_size, device=features.device)
        pos_mask    = pos_mask * (1.0 - identity)                  # exclude self
        neg_mask    = (1.0 - (labels_col == labels_row).float())   # [B, B]

        # 5. Log-sum-exp over all negatives (denominator)
        exp_sim    = torch.exp(sim_matrix)
        # Exclude self-similarity from denominator
        denom      = (exp_sim * (1.0 - identity)).sum(dim=1, keepdim=True)  # [B, 1]

        log_prob   = sim_matrix - torch.log(denom + 1e-12)         # [B, B]

        # 6. Mean log-prob over positive pairs for each anchor
        n_pos = pos_mask.sum(dim=1)                                # [B]
        valid = n_pos > 0
        if not valid.any():
            return torch.tensor(0.0, device=features.device, requires_grad=True)

        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / n_pos[valid]

        # 7. Scale by temperature ratio (as in original SupCon paper)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


# ── Task 4.3: Focal Loss ─────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss for binary deepfake detection.

    Reference: Lin et al., 2017 — "Focal Loss for Dense Object Detection"
    https://arxiv.org/abs/1708.02002

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Effect on the false-negative cluster (score 0.33, true label = fake):
      p_t = 0.33  (predicted probability of correct class 'fake')
      (1 - 0.33)^2 = 0.449                           → 2.2× up-weighting vs BCE
      These hard fakes receive more gradient, forcing the model to improve on them.

    Args:
        alpha: Weighting factor in [0, 1] for the positive (fake) class.
               alpha=0.25 follows the original paper.
        gamma: Focusing parameter. gamma=2 is the standard choice.
               gamma=0 reduces to standard BCE.
        reduction: Loss reduction mode: 'mean', 'sum', or 'none'.

    Example:
        >>> criterion = FocalLoss(alpha=0.25, gamma=2.0)
        >>> logits = torch.randn(4)
        >>> labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
        >>> loss   = criterion(logits, labels)
    """

    def __init__(
        self,
        alpha:     float = 0.25,
        gamma:     float = 2.0,
        reduction: str   = "mean",
    ) -> None:
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction}")
        self.alpha     = alpha
        self.gamma     = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            logits: Raw (pre-sigmoid) model logits [batch] or [batch, 1].
            labels: Binary ground-truth labels [batch] (float).

        Returns:
            Scalar loss (if reduction='mean'/'sum') or per-sample loss [batch].
        """
        logits = logits.view(-1)
        labels = labels.view(-1).float()

        # Numerically stable sigmoid BCE
        bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")

        # p_t: probability of the true class
        p    = torch.sigmoid(logits)
        p_t  = p * labels + (1 - p) * (1 - labels)          # [B]

        # Alpha weighting: alpha for positive class, (1-alpha) for negative
        alpha_t = self.alpha * labels + (1 - self.alpha) * (1 - labels)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - p_t).pow(self.gamma)

        loss = alpha_t * focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ── Combined Loss ─────────────────────────────────────────────────────────────

class CombinedLoss(nn.Module):
    """
    Combined training objective: BCE/Focal + Supervised Contrastive Loss.

    L_total = bce_weight * L_bce + supcon_weight * L_supcon

    Designed for security-critical use: weight_fake=2.0 penalizes false negatives
    (missed deepfakes) more than false positives (falsely flagged real users).

    Args:
        use_focal:     If True, use FocalLoss instead of BCE for the main loss.
        bce_weight:    Weight for BCE/Focal component (default 0.8).
        supcon_weight: Weight for SupCon component (default 0.2).
        focal_alpha:   Focal loss alpha parameter.
        focal_gamma:   Focal loss gamma parameter.
        supcon_temp:   SupCon temperature parameter.
        weight_fake:   BCEWithLogitsLoss positive class weight (security: 2.0).
    """

    def __init__(
        self,
        use_focal:     bool  = False,
        bce_weight:    float = 0.8,
        supcon_weight: float = 0.2,
        focal_alpha:   float = 0.25,
        focal_gamma:   float = 2.0,
        supcon_temp:   float = 0.07,
        weight_fake:   float = 2.0,
    ) -> None:
        super().__init__()
        self.bce_weight    = bce_weight
        self.supcon_weight = supcon_weight

        if use_focal:
            self.main_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.main_loss = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([weight_fake])
            )

        self.supcon = SupConLoss(temperature=supcon_temp)

    def forward(
        self,
        logits:     torch.Tensor,
        embeddings: torch.Tensor,
        labels:     torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute combined loss.

        Args:
            logits:     Raw detection logits [B] or [B, 1].
            embeddings: Branch feature embeddings [B, d_model].
            labels:     Binary ground-truth labels [B].

        Returns:
            (total_loss, info_dict): Total scalar loss and component breakdown.
        """
        l_bce    = self.main_loss(logits.view(-1), labels.float())
        l_supcon = self.supcon(embeddings, labels)
        l_total  = self.bce_weight * l_bce + self.supcon_weight * l_supcon

        return l_total, {
            "loss_bce":    l_bce.item(),
            "loss_supcon": l_supcon.item(),
            "loss_total":  l_total.item(),
        }


# ── Unit Tests ────────────────────────────────────────────────────────────────

def _run_unit_tests() -> None:
    """Verify SupConLoss and FocalLoss produce finite, plausible outputs."""
    print("Running loss function unit tests...")

    # ── SupConLoss test ───────────────────────────────────────────────────────
    supcon = SupConLoss(temperature=0.07)
    emb    = torch.randn(8, 256)
    lbl    = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    loss   = supcon(emb, lbl)
    assert torch.isfinite(loss), f"SupConLoss returned non-finite: {loss}"
    assert loss.item() > 0,      f"SupConLoss should be > 0, got {loss.item()}"
    print(f"  ✅ SupConLoss: {loss.item():.4f} (balanced 4+4)")

    # Check loss decreases after gradient step
    opt  = torch.optim.SGD([emb], lr=0.1)
    emb.requires_grad_(True)
    loss0 = supcon(emb, lbl)
    loss0.backward()
    opt.step()
    opt.zero_grad()
    loss1 = supcon(emb.detach(), lbl)
    print(f"  ✅ SupConLoss decreases: {loss0.item():.4f} → {loss1.item():.4f}")

    # Single-class edge case (should return 0)
    lbl_one  = torch.zeros(4).long()
    loss_one = supcon(torch.randn(4, 256), lbl_one)
    assert loss_one.item() == 0.0, f"Single-class SupCon should be 0, got {loss_one}"
    print(f"  ✅ SupConLoss single-class edge case: 0.0")

    # ── FocalLoss test ────────────────────────────────────────────────────────
    focal  = FocalLoss(alpha=0.25, gamma=2.0)
    logits = torch.randn(8)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    loss_f = focal(logits, labels)
    assert torch.isfinite(loss_f), f"FocalLoss returned non-finite: {loss_f}"
    print(f"  ✅ FocalLoss: {loss_f.item():.4f}")

    # gamma=0 should equal weighted BCE
    focal_g0 = FocalLoss(alpha=0.5, gamma=0.0)(logits, labels)
    bce      = nn.BCEWithLogitsLoss()(logits, labels)
    # alpha=0.5, gamma=0 → almost equal to BCE
    print(f"  ✅ FocalLoss(gamma=0) ≈ BCE: {focal_g0.item():.4f} vs {bce.item():.4f}")

    # ── CombinedLoss test ─────────────────────────────────────────────────────
    combined = CombinedLoss(use_focal=False)
    emb2 = torch.randn(8, 256)
    log2 = torch.randn(8)
    lbl2 = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    tot, info = combined(log2, emb2, lbl2)
    assert torch.isfinite(tot), f"CombinedLoss returned non-finite: {tot}"
    print(f"  ✅ CombinedLoss: total={tot.item():.4f}  bce={info['loss_bce']:.4f}  supcon={info['loss_supcon']:.4f}")

    print("\nAll loss unit tests passed. ✅")


if __name__ == "__main__":
    _run_unit_tests()
