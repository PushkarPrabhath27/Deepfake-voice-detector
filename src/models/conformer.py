"""
Task 4.1 — Conformer Block and Branch
======================================
Drop-in replacement for TransformerBranch in the CIA-FG DeepFakeDetector.
Architecture: Feed-Forward → MHSA → ConvModule → Feed-Forward → LayerNorm
(standard Conformer as proposed in Gulati et al., 2020)

The ConvModule adds local temporal pattern capture that standard MHSA misses —
critical for detecting codec-specific compression artifacts in speech sequences.

Usage:
    from src.models.conformer import ConformerBranch
    # Drop-in replacement:
    self.mel_b = ConformerBranch(in_ch=1, freq_bins=128)   # identical interface

Author: CIA-FG Engineering
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FeedForwardModule(nn.Module):
    """
    Conformer Feed-Forward module with pre-norm and half-step scaling.

    Args:
        d_model:  Model dimension.
        ff_mult:  Feed-forward expansion multiplier.
        dropout:  Dropout probability.
    """

    def __init__(self, d_model: int, ff_mult: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net  = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.SiLU(),                              # Swish ≈ SiLU
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.net(self.norm(x))         # half-step scaling


class _ConvModule(nn.Module):
    """
    Conformer Convolution module.

    Structure:
        LayerNorm → PointwiseConv(d→2d) → GLU → DepthwiseConv → BatchNorm → Swish
        → PointwiseConv(d→d) → Dropout

    Args:
        d_model:     Model dimension.
        kernel_size: Depthwise convolution kernel size (odd number).
        dropout:     Dropout probability.
    """

    def __init__(
        self,
        d_model:     int,
        kernel_size: int   = 31,
        dropout:     float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, f"kernel_size must be odd, got {kernel_size}"
        padding = (kernel_size - 1) // 2

        self.norm         = nn.LayerNorm(d_model)
        self.pw_conv1     = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw_conv      = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size, padding=padding, groups=d_model
        )
        self.batch_norm   = nn.BatchNorm1d(d_model)
        self.pw_conv2     = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout      = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        residual = x
        x = self.norm(x)
        x = x.transpose(1, 2)                      # → [B, d_model, T]
        x = self.pw_conv1(x)                       # → [B, 2*d_model, T]
        x = F.glu(x, dim=1)                        # → [B, d_model, T]
        x = self.dw_conv(x)
        x = self.batch_norm(x)
        x = F.silu(x)                              # Swish
        x = self.pw_conv2(x)
        x = self.dropout(x)
        x = x.transpose(1, 2)                      # → [B, T, d_model]
        return residual + x


class ConformerBlock(nn.Module):
    """
    Single Conformer encoder block.

    Structure: FF(0.5×) → MHSA → ConvModule → FF(0.5×) → LayerNorm

    Args:
        d_model:     Model dimension.
        num_heads:   Number of attention heads.
        kernel_size: Depthwise conv kernel size.
        ff_mult:     Feed-forward expansion factor.
        dropout:     Dropout probability.
    """

    def __init__(
        self,
        d_model:     int,
        num_heads:   int,
        kernel_size: int   = 31,
        ff_mult:     int   = 4,
        dropout:     float = 0.1,
    ) -> None:
        super().__init__()
        self.ff1       = _FeedForwardModule(d_model, ff_mult, dropout)
        self.mhsa_norm = nn.LayerNorm(d_model)
        self.mhsa      = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                               batch_first=True)
        self.mhsa_drop = nn.Dropout(dropout)
        self.conv      = _ConvModule(d_model, kernel_size, dropout)
        self.ff2       = _FeedForwardModule(d_model, ff_mult, dropout)
        self.final_norm= nn.LayerNorm(d_model)

    def forward(
        self,
        x:           torch.Tensor,
        attn_mask:   Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:                Input [B, T, d_model].
            attn_mask:        Optional attention mask.
            key_padding_mask: Optional key padding mask.

        Returns:
            Output [B, T, d_model].
        """
        # 1. Feed-Forward (half-step)
        x = x + self.ff1(x)

        # 2. Multi-Head Self-Attention
        xn = self.mhsa_norm(x)
        attn_out, _ = self.mhsa(xn, xn, xn, attn_mask=attn_mask,
                                 key_padding_mask=key_padding_mask,
                                 need_weights=False)
        x = x + self.mhsa_drop(attn_out)

        # 3. Convolution Module
        x = self.conv(x)

        # 4. Feed-Forward (half-step)
        x = x + self.ff2(x)

        # 5. Final LayerNorm
        return self.final_norm(x)


class ConformerBranch(nn.Module):
    """
    Conformer branch — drop-in replacement for TransformerBranch.

    Identical input/output interface:
        Input:  (batch, in_ch, freq_bins, time)
        Output: (batch, 1)  when feat=False (default, classifier head)
                (batch, d_model)  when feat=True (for feature extraction)

    Args:
        in_ch:       Number of input channels.
        freq_bins:   Number of frequency bins.
        d_model:     Model dimension (default 256, same as TransformerBranch).
        num_layers:  Number of Conformer blocks.
        num_heads:   Attention heads per block.
        kernel_size: Depthwise conv kernel size.
        dropout:     Dropout probability.
    """

    def __init__(
        self,
        in_ch:       int,
        freq_bins:   int,
        d_model:     int   = 256,
        num_layers:  int   = 4,
        num_heads:   int   = 8,
        kernel_size: int   = 31,
        dropout:     float = 0.1,
    ) -> None:
        super().__init__()
        self.proj    = nn.Sequential(
            nn.Linear(freq_bins * in_ch, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_enc = nn.Parameter(torch.randn(1, 201, d_model) * 0.02)
        self.layers  = nn.ModuleList([
            ConformerBlock(d_model, num_heads, kernel_size, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.clf     = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, feat: bool = False) -> torch.Tensor:
        """
        Args:
            x:    Input tensor [B, in_ch, freq_bins, T].
            feat: If True, return pooled features [B, d_model]. Else return logit [B, 1].

        Returns:
            Feature vector or logit.
        """
        B, C, F, T = x.shape
        # Flatten channels × freq → project to d_model, shape [B, T, d_model]
        x = self.proj(x.permute(0, 3, 1, 2).reshape(B, T, -1))
        # Add positional encoding (trim if T < 201)
        x = x + self.pos_enc[:, :T, :]
        for layer in self.layers:
            x = layer(x)
        x = x.mean(dim=1)                           # temporal pooling → [B, d_model]
        return x if feat else self.clf(x)


# ── Unit Test ─────────────────────────────────────────────────────────────────

def _run_unit_test() -> None:
    """Verify ConformerBranch output shapes match TransformerBranch interface."""
    print("Running ConformerBranch unit tests...")

    test_cases = [
        {"name": "mel_branch",   "in_ch": 1, "freq_bins": 128},
        {"name": "cqt_branch",   "in_ch": 1, "freq_bins": 84},
        {"name": "phase_branch", "in_ch": 2, "freq_bins": 257},
    ]

    for tc in test_cases:
        branch    = ConformerBranch(in_ch=tc["in_ch"], freq_bins=tc["freq_bins"])
        x         = torch.randn(2, tc["in_ch"], tc["freq_bins"], 201)
        out_logit = branch(x, feat=False)
        out_feat  = branch(x, feat=True)

        assert out_logit.shape == (2, 1), (
            f"[{tc['name']}] Logit shape {out_logit.shape} != (2, 1)"
        )
        assert out_feat.shape == (2, 256), (
            f"[{tc['name']}] Feature shape {out_feat.shape} != (2, 256)"
        )
        n_params = sum(p.numel() for p in branch.parameters())
        print(f"  ✅ {tc['name']:14s} — logit={out_logit.shape}, feat={out_feat.shape}, params={n_params:,}")

    print("All ConformerBranch unit tests passed.")


if __name__ == "__main__":
    _run_unit_test()
