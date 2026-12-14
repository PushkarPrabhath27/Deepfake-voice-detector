"""
Positional Encoding — Learned and Sinusoidal
================================================
Provides temporal position information to the transformer. Implements
both learned (default, better for fixed-length) and sinusoidal (for
ablation) variants.

Author: Pushkal
"""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Add positional information to token embeddings.

    Supports two modes:
    - Learned (default): nn.Embedding over positions, better for fixed-length
    - Sinusoidal: Classic Vaswani et al. encoding, for ablation studies

    Args:
        d_model: Embedding dimension. Default 256.
        max_len: Maximum sequence length. Default 201.
        dropout: Dropout rate. Default 0.1.
        learned: If True, use learned embeddings. If False, sinusoidal.
    """

    def __init__(
        self,
        d_model: int = 256,
        max_len: int = 201,
        dropout: float = 0.1,
        learned: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(p=dropout)
        self.learned = learned

        if learned:
            # Learned positional embeddings
            self.pos_embedding = nn.Embedding(max_len, d_model)
            nn.init.trunc_normal_(self.pos_embedding.weight, std=0.02)
        else:
            # Sinusoidal positional encoding (Vaswani et al.)
            pe = self._build_sinusoidal(d_model, max_len)
            self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Token embeddings [B, T, d_model].

        Returns:
            Position-aware embeddings [B, T, d_model].
        """
        T = x.size(1)

        if self.learned:
            positions = torch.arange(T, device=x.device)
            pos_enc = self.pos_embedding(positions)  # [T, d_model]
            x = x + pos_enc.unsqueeze(0)  # Broadcast over batch
        else:
            x = x + self.pe[:, :T, :]

        return self.dropout(x)

    @staticmethod
    def _build_sinusoidal(d_model: int, max_len: int) -> torch.Tensor:
        """Build sinusoidal positional encoding table.

        Args:
            d_model: Embedding dimension.
            max_len: Maximum sequence length.

        Returns:
            Positional encoding tensor [1, max_len, d_model].
        """
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe.unsqueeze(0)  # [1, max_len, d_model]
