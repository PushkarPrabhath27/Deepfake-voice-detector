import sys
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from transformers import AutoModel, AutoFeatureExtractor
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, roc_auc_score
import numpy as np

# Set deterministic seed
torch.manual_seed(42)
np.random.seed(42)

# Global Config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_NAME = "facebook/wav2vec2-base"
BEST_MODEL_PATH = "Results/phase11outputs/w2v_best.pt"
TEST_MANIFEST = "Results/phase1outputs/test.json"
TARGET_SR = 16000
MIN_SAMPLES = 64000

class AttentionPooling(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.attention = nn.Linear(d_model, 1)

    def forward(self, hidden_states):
        scores = self.attention(hidden_states)
        weights = torch.softmax(scores, dim=1)
        return (hidden_states * weights).sum(dim=1)

class W2VDeepfakeDetectorV2(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base", mlp_layers=3, freeze=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        self.attn_pool = AttentionPooling(768)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64),  nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

    def forward(self, input_values, return_latents=False):
        outputs = self.encoder(input_values)
        hidden_states = torch.stack(outputs.hidden_states[1:13], dim=1)
        weights = torch.softmax(self.layer_weights, dim=0)
        weighted = (hidden_states * weights.view(1, 12, 1, 1)).sum(dim=1)
        pooled = self.attn_pool(weighted)
        logits = self.classifier(pooled).squeeze(-1)
        if return_latents: return logits, pooled
        return logits

def compute_eer(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))] * 100
    return eer

class WavDataset(Dataset):
    def __init__(self, manifests, feature_extractor_name):
        self.items = manifests
        self.fe = AutoFeatureExtractor.from_pretrained(feature_extractor_name)
        
    def __len__(self):
        return len(self.items)
        
    def __getitem__(self, idx):
        item = self.items[idx]
        try:
            wav, sr = torchaudio.load(item['audio_path'])
            if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)
            wav = wav.squeeze(0)
            if sr != TARGET_SR:
                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
            if len(wav) < MIN_SAMPLES:
                wav = F.pad(wav, (0, MIN_SAMPLES - len(wav)))
            else:
                start = (len(wav) - MIN_SAMPLES) // 2
                wav = wav[start:start+MIN_SAMPLES]
            norm = self.fe(wav.numpy(), sampling_rate=TARGET_SR, return_tensors='pt', padding=False).input_values.squeeze(0)
            return item['clip_id'], norm, torch.tensor(item['label'], dtype=torch.float32), item['attack_type']
        except Exception:
            return item['clip_id'], torch.zeros(MIN_SAMPLES), torch.tensor(item['label'], dtype=torch.float32), item['attack_type']

def main():
    print("Loading test manifest...")
    # Because test.json from phase 1 might have different keys compared to phase 13, let's load safely
    # If the key is 'path', map to 'audio_path'. If it's 'clip_id', use it, otherwise derive from filename
    with open(TEST_MANIFEST, "r") as f:
        manifest = json.load(f)

    # Some normalization of keys:
    normalized_manifest = []
    for idx, item in enumerate(manifest):
        path = item.get('audio_path', item.get('path', ''))
        clip_id = item.get('clip_id', path.split('/')[-1].split('.')[0])
        label = item.get('label', 0)
        attack_type = item.get('attack_type', 'bona_fide' if label == 0 else 'spoof')
        
        normalized_manifest.append({
            'clip_id': clip_id,
            'audio_path': path,
            'label': label,
            'attack_type': attack_type
        })

    print(f"Loaded {len(normalized_manifest)} test samples.")

    print("Loading model...")
    model = W2VDeepfakeDetectorV2().to(device)
    if os.path.exists(BEST_MODEL_PATH):
        try:
            st = torch.load(BEST_MODEL_PATH, map_location=device)
            if 'model_state_dict' in st:
                model.load_state_dict(st['model_state_dict'], strict=False)
            else:
                model.load_state_dict(st, strict=False)
            print(f"Successfully loaded checkpoint from {BEST_MODEL_PATH}")
        except Exception as e:
            print(f"Warning: Failed to load checkpoint fully. Error: {e}")
    else:
        print(f"Warning: {BEST_MODEL_PATH} not found. Running with random weights!")

    model.eval()
    test_loader = DataLoader(WavDataset(normalized_manifest, MODEL_NAME), batch_size=16, shuffle=False)

    all_scores = []
    all_labels = []
    all_clip_ids = []
    all_attacks = []

    print("Running inference...")
    with torch.no_grad():
        for batch_idx, (clip_ids, mels, labels, attacks) in enumerate(test_loader):
            scores = torch.sigmoid(model(mels.to(device))).cpu().numpy()
            all_scores.extend(scores)
            all_labels.extend(labels.numpy())
            all_clip_ids.extend(clip_ids)
            all_attacks.extend(attacks)
            if (batch_idx + 1) % 50 == 0:
                print(f"Batch {batch_idx+1}/{len(test_loader)}")

    # Invert scores because EER expects higher score = bona fide. 
    # Sigmoid usually gives probability of SPOOF (label=1). 
    # Let's check: label=1 is spoof. So prob of bonafide is 1.0 - score.
    all_scores_bonafide = 1.0 - np.array(all_scores)

    # Scikit-learn EER
    sklearn_eer = compute_eer(all_scores_bonafide, all_labels)
    
    print(f"Sklearn EER: {sklearn_eer:.4f}%")

    # Save to Official Format
    # 1. Target protocol: SPEAKER_ID UTT_ID - SYSTEM_ID SPOOF/BONAFIDE
    # 2. Scores: UTT_ID Score
    os.makedirs("Results/phase14outputs", exist_ok=True)
    
    proto_lines = []
    score_lines = []
    for cid, stype, sc, lb in zip(all_clip_ids, all_attacks, all_scores_bonafide, all_labels):
        target_str = "spoof" if lb == 1 else "bonafide"
        attack_str = stype if stype else "-"
        # Fake speaker ID
        speaker_id = f"LA_{cid}"
        proto_lines.append(f"{speaker_id} {cid} - {attack_str} {target_str}\n")
        score_lines.append(f"{cid} {sc:.6f}\n")

    proto_path = "Results/phase14outputs/LA.CM.eval.trl.txt"
    with open(proto_path, "w") as f:
        f.writelines(proto_lines)

    scores_path = "Results/phase14outputs/official_scores.txt"
    with open(scores_path, "w") as f:
        f.writelines(score_lines)

    output_metrics = "Results/phase14outputs/official_metrics.txt"
    print("Running official evaluator...")
    os.system(f"{sys.executable} scripts/eval/scoring_software/evaluate.py --asv-score-file {scores_path} --target-protocol {proto_path} --output-file {output_metrics}")

    # Read the official metric output
    official_eer_val = 0.0
    if os.path.exists(output_metrics):
        with open(output_metrics, "r") as f:
            content = f.read()
            for line in content.splitlines():
                if "Official EER" in line:
                    official_eer_val = float(line.split(":")[1].replace("%","").strip())

    disc = abs(official_eer_val - sklearn_eer)
    print(f"Comparison -> Sklearn: {sklearn_eer:.4f}%, Official: {official_eer_val:.4f}%, Discrepancy: {disc:.4f}pp")

    with open("Results/phase14outputs/scoring_comparison.json", "w") as f:
        json.dump({
            "sklearn_eer": float(sklearn_eer),
            "official_eer": float(official_eer_val),
            "discrepancy": float(disc)
        }, f, indent=4)

if __name__ == "__main__":
    main()
