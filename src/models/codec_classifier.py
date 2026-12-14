"""
Codec Classifier & Learned Gating Network — CIA-FG Core
=========================================================
Identifies which codec degraded the audio from concatenated branch
features. Uses a **learned GatingNetwork MLP** to map codec probabilities
to branch importance weights — trained end-to-end via backpropagation.

The GatingNetwork replaces the previous hard-coded mapping and learns the
optimal codec→branch assignment from data. Post-training, the learned
weight matrix can be visualized as a 5×3 heatmap to verify which spectral
view is most informative under each codec.

Author: Pushkal
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatingNetwork(nn.Module):
    """Learned codec-to-branch gating MLP.

    Maps soft codec probabilities [B, num_codecs] to branch importance
    weights [B, num_branches] via a small MLP trained end-to-end.

    This replaces the previous hard-coded mapping:
        (old) g_mel = P(G711u) + P(G711a)   ← fixed, untrained
        (new) g = MLP(codec_probs)           ← learned, end-to-end

    Architecture:
        Linear(5, 32) → ReLU → Linear(32, 3) → Softmax

    ~200 trainable parameters. Softmax ensures gate weights sum to 1.

    Args:
        num_codecs: Number of codec types. Default 5.
        num_branches: Number of spectrogram branches. Default 3.
        hidden_dim: Hidden layer size. Default 32.
    """

    def __init__(
        self,
        num_codecs: int = 5,
        num_branches: int = 3,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.num_branches = num_branches
        self.gate_mlp = nn.Sequential(
            nn.Linear(num_codecs, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_branches),
            nn.Softmax(dim=-1),
        )

    def forward(self, codec_probs: torch.Tensor) -> torch.Tensor:
        """Compute learned gate weights from codec probabilities.

        Args:
            codec_probs: Soft codec probabilities [B, num_codecs].

        Returns:
            Gate weights [B, num_branches] summing to 1 per sample.
        """
        return self.gate_mlp(codec_probs)

    def get_gate_matrix(self) -> torch.Tensor:
        """Visualize the learned codec→branch mapping.

        Creates a 5×3 matrix by passing one-hot codec vectors through
        the gating network. Useful for paper figure / post-training analysis.

        Returns:
            Gate matrix [num_codecs, num_branches] — each row sums to 1.
        """
        with torch.no_grad():
            device = next(self.parameters()).device
            # One-hot for each codec
            eye = torch.eye(5, device=device)
            return self.gate_mlp(eye)  # [5, 3]


class CodecClassifier(nn.Module):
    """Classify codec type from concatenated branch features.

    Takes the concatenated pooled features from all three transformer
    branches [B, 3*d_model] and predicts a soft probability distribution
    over the 5 codec types.

    During inference, codec probabilities are passed to the GatingNetwork
    which produces learned branch importance weights for CIA-FG fusion.

    Architecture:
        Linear(768, 256) → LayerNorm → GELU → Dropout(0.1) →
        Linear(256, 128) → LayerNorm → GELU → Dropout(0.1) →
        Linear(128, 5)

    Args:
        input_dim: Concatenated feature dimension. Default 768 (3×256).
        hidden_dim_1: First hidden layer dim. Default 256.
        hidden_dim_2: Second hidden layer dim. Default 128.
        num_codecs: Number of codec classes. Default 5.
        dropout: Dropout rate. Default 0.1.
    """

    # Codec index mapping — must match phone_channel_simulator.CODEC_INDEX
    G711_ULAW_IDX = 0
    G711_ALAW_IDX = 1
    AMR_NB_IDX = 2
    OPUS_IDX = 3
    GSM_IDX = 4

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim_1: int = 256,
        hidden_dim_2: int = 128,
        num_codecs: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_codecs = num_codecs

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.LayerNorm(hidden_dim_2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, num_codecs),
        )

    def forward(self, pooled_features: torch.Tensor) -> torch.Tensor:
        """Predict codec probabilities.

        Args:
            pooled_features: Concatenated branch features [B, 3*d_model].

        Returns:
            Codec logits [B, num_codecs]. Apply softmax externally for
            probabilities (cross-entropy loss expects raw logits).
        """
        return self.classifier(pooled_features)

    def predict_probs(self, pooled_features: torch.Tensor) -> torch.Tensor:
        """Get softmax probabilities for gating.

        Args:
            pooled_features: [B, 3*d_model].

        Returns:
            Soft codec probabilities [B, num_codecs].
        """
        logits = self.forward(pooled_features)
        return F.softmax(logits, dim=-1)
