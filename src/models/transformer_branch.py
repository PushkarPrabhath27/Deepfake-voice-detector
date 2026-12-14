"""
Transformer Branch — Single-View Spectrogram Encoder
=======================================================
One of three weight-independent transformer encoders, each processing a
different spectrogram view (Mel, CQT, or Phase). Uses pre-norm transformer
layers with MC Dropout capability.

Architecture:
  PatchEmbedding → PositionalEncoding → 4× PreNormTransformerLayer
  → Global Average Pooling → Classification Head

Author: Pushkal
"""

import torch
import torch.nn as nn
from typing import Optional

from src.models.patch_embedding import PatchEmbedding
from src.models.positional_encoding import PositionalEncoding


class PreNormTransformerLayer(nn.Module):
    """Pre-norm Transformer encoder layer.

    LayerNorm is applied BEFORE attention and FFN (not after). This is
    the pre-norm variant which trains more stably than post-norm.

    Args:
        d_model: Model dimension. Default 256.
        nhead: Number of attention heads. Default 8.
        dim_feedforward: FFN hidden size. Default 1024.
        dropout: Dropout rate. Default 0.1.
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Pre-norm components
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass with pre-norm residual connections.

        Args:
            x: Input tensor [B, T, d_model].
            src_mask: Optional attention mask.
            src_key_padding_mask: Optional key padding mask.

        Returns:
            Output tensor [B, T, d_model].
        """
        # Pre-norm self-attention
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(
            normed, normed, normed,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
        )
        x = x + self.dropout1(attn_out)

        # Pre-norm FFN
        normed = self.norm2(x)
        ffn_out = self.ffn(normed)
        x = x + self.dropout2(ffn_out)

        return x


class TransformerBranch(nn.Module):
    """Single-view Transformer encoder for spectrogram classification.

    Processes one spectrogram type (Mel, CQT, or Phase) through:
    1. PatchEmbedding: [B, C, F, T] → [B, T, d_model]
    2. PositionalEncoding: [B, T, d_model]
    3. N × PreNormTransformerLayer: [B, T, d_model]
    4. Global Average Pooling: [B, d_model]
    5. Classification Head: [B, 1] (raw logit)

    Args:
        input_channels: Number of input channels (1 or 2).
        freq_bins: Number of frequency bins (128/84/257).
        d_model: Embedding dimension. Default 256.
        nhead: Number of attention heads. Default 8.
        num_layers: Number of transformer layers. Default 4.
        dim_feedforward: FFN hidden size. Default 1024.
        max_len: Maximum sequence length. Default 201.
        dropout: Dropout rate. Default 0.1.
        learned_pos_encoding: If True, use learned; if False, sinusoidal.
    """

    def __init__(
        self,
        input_channels: int,
        freq_bins: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        max_len: int = 201,
        dropout: float = 0.1,
        learned_pos_encoding: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self._mc_dropout_active = False

        # ── Components ───────────────────────────────────────────────────
        self.patch_embedding = PatchEmbedding(
            input_channels=input_channels,
            freq_bins=freq_bins,
            d_model=d_model,
            dropout=dropout,
        )

        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
            learned=learned_pos_encoding,
        )

        # Stack of pre-norm transformer layers
        self.layers = nn.ModuleList([
            PreNormTransformerLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        # Final layer norm (applied after all transformer layers)
        self.final_norm = nn.LayerNorm(d_model)

        # Classification head: raw logit output
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the branch.

        Args:
            x: Input spectrogram [B, C, F, T].

        Returns:
            logit: Raw classification logit [B, 1].
        """
        # PatchEmbedding: [B, C, F, T] → [B, T, d_model]
        x = self.patch_embedding(x)

        # Positional encoding
        x = self.positional_encoding(x)

        # Transformer layers
        for layer in self.layers:
            x = layer(x)

        # Final layer norm
        x = self.final_norm(x)

        # Global average pooling over time: [B, T, d_model] → [B, d_model]
        pooled = x.mean(dim=1)

        # Classification head
        logit = self.classifier(pooled)  # [B, 1]

        return logit

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled features without classification head.

        Used by CodecClassifier which needs concatenated branch features.

        Args:
            x: Input spectrogram [B, C, F, T].

        Returns:
            Pooled features [B, d_model].
        """
        x = self.patch_embedding(x)
        x = self.positional_encoding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return x.mean(dim=1)  # [B, d_model]

    def enable_mc_dropout(self) -> None:
        """Enable MC Dropout mode — keeps dropout active during eval.

        Call this ONLY for MC Dropout uncertainty estimation inference.
        Standard evaluation should NOT use this.
        """
        self._mc_dropout_active = True
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()

    def disable_mc_dropout(self) -> None:
        """Disable MC Dropout — restore standard eval mode."""
        self._mc_dropout_active = False
        self.eval()

    def train(self, mode: bool = True):
        """Override train() to respect MC Dropout state.

        When MC Dropout is active, dropout modules stay in train mode
        even when the rest of the model is set to eval.
        """
        result = super().train(mode)
        if not mode and self._mc_dropout_active:
            # Re-enable dropout modules for MC Dropout
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.train()
        return result
