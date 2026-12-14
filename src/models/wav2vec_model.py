import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

class W2VDeepfakeDetector(nn.Module):
    """
    Phase 11: Wav2Vec2-based deepfake voice detector.
    Uses a pre-trained frozen facebook/wav2vec2-base encoder
    with a trainable 3-layer MLP classification head.
    """
    def __init__(self):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        for p in self.encoder.parameters(): 
            p.requires_grad = False
            
        self.clf = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Raw normalized audio waveform tensor [B, L]
        Returns:
            Logits tensor [B]
        """
        with torch.no_grad(): 
            feat = self.encoder(x).last_hidden_state
        # Global average pooling over time
        return self.clf(feat.mean(dim=1)).squeeze(-1)
