"""
Patch Embedding — Spectrogram to Token Projection
====================================================
Projects the frequency dimension of each spectrogram time-frame into
the model's embedding dimension `d_model`. Each time frame becomes a
token; frequency bins are the token features.

Input:  [B, C, F, T] — batch, channels, frequency, time
Output: [B, T, d_model]

For phase spectrograms with C=2 channels, channels are concatenated
before projection: input_features = F * C.

Author: Pushkal
"""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Project spectrogram frequency bins to d_model dimension.

    Treats each time frame as a token. Frequency bins (optionally
    concatenated across channels) are the raw token features, projected
    to d_model via a learned linear transform.

    Args:
        input_channels: Number of input channels (1 for mel/cqt, 2 for phase).
        freq_bins: Number of frequency bins (128 for mel, 84 for cqt, 257 for phase).
        d_model: Output embedding dimension. Default 256.
        dropout: Dropout rate. Default 0.1.
    """

    def __init__(
        self,
        input_channels: int,
        freq_bins: int,
        d_model: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.freq_bins = freq_bins
        self.d_model = d_model

        # Input features: flatten channels × frequency
        input_features = input_channels * freq_bins

        self.projection = nn.Sequential(
            nn.Linear(input_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project spectrogram to token embeddings.

        Args:
            x: Input tensor [B, C, F, T] where:
                B = batch size
                C = channels (1 for mel/cqt, 2 for phase)
                F = frequency bins
                T = time frames

        Returns:
            Token embeddings [B, T, d_model].
        """
        B, C, F, T = x.shape

        # Reshape: [B, C, F, T] → [B, T, C*F]
        # Transpose to [B, T, C, F] first, then flatten C and F
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, T, C, F]
        x = x.view(B, T, C * F)  # [B, T, C*F]

        # Project to d_model
        x = self.projection(x)  # [B, T, d_model]

        return x
