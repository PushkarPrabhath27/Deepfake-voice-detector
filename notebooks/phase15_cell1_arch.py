import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import numpy as np
import json
import os
import glob
import shutil
from transformers import WavLMModel, Wav2Vec2FeatureExtractor
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Dataset, DataLoader

TARGET_SR    = 16000
CLIP_SAMPLES = 64000
BATCH_SIZE   = 32
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device} | GPUs: {torch.cuda.device_count()}")

class AttentionPooling(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.attention = nn.Linear(d_model, 1)
    def forward(self, hidden_states):
        scores  = self.attention(hidden_states)
        weights = torch.softmax(scores, dim=1)
        return (hidden_states * weights).sum(dim=1)

class WavLMDeepfakeDetectorV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = WavLMModel.from_pretrained(
            "microsoft/wavlm-base-plus", output_hidden_states=True)
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        self.attn_pool     = AttentionPooling(768)
        self.classifier    = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64),  nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
    def forward(self, input_values):
        with torch.no_grad():
            out    = self.encoder(input_values)
            hidden = torch.stack(out.hidden_states[1:], dim=1)
        w      = torch.softmax(self.layer_weights, dim=0)
        wtd    = (hidden * w.view(1,12,1,1)).sum(dim=1)
        pooled = self.attn_pool(wtd)
        return self.classifier(pooled).squeeze(-1)

test_model = WavLMDeepfakeDetectorV2()
trainable = sum(p.numel() for p in test_model.parameters() if p.requires_grad)
print(f"Trainable params: {trainable:,}")
assert 200_000 < trainable < 230_000, (
    f"STOP: Trainable params {trainable:,} do not match Phase 13 (~214K). Fix architecture.")
del test_model
print("Architecture guard passed.")
