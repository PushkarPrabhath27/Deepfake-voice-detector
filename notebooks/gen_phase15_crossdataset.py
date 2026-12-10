import nbformat as nbf
import os

nb = nbf.v4.new_notebook()

# --- CELL 1: VERIFIED PATH RESOLVER (VERSION 10.1) ---
code_1 = r"""import sys, os, time
START_TIME = time.time()

def log(msg):
    elapsed = time.time() - START_TIME
    print(f"[T+{elapsed:6.1f}s] {msg}", flush=True)

log("=== TRACK C V10.1 STARTED ===")
log(f"Python: {sys.version}")

# ── Dynamic Path Resolver ─────────────────────────────────────────
def resolve_path(*candidates):
    for path in candidates:
        if os.path.exists(path):
            return path
    log("ERROR: None of these paths exist:")
    for p in candidates:
        log(f"  {p}")
    log("Filesystem snapshot for debugging:")
    try:
        log(f"  /kaggle/input contents: {os.listdir('/kaggle/input')}")
    except: pass
    try:
        log(f"  /kaggle/input/datasets contents: {os.listdir('/kaggle/input/datasets')}")
    except: pass
    try:
        for user in os.listdir('/kaggle/input/datasets'):
            user_path = f'/kaggle/input/datasets/{user}'
            log(f"  /kaggle/input/datasets/{user}/: {os.listdir(user_path)}")
    except: pass
    raise RuntimeError("Path not found. Verify the coordinate in Cell 1.")

# ── Resolve All Paths (Verified from V10 Debug Logs) ─────────────
AUDIO_DIR = resolve_path(
    # Verified Candidate for simontrann mount
    '/kaggle/input/datasets/simontrann/asvspoof2021-la-eval/ASVspoof2021_LA_eval/flac',
    '/kaggle/input/datasets/simontrann/asvspoof2021-la-eval/flac',
    '/kaggle/input/datasets/simontrann/asvspoof2021-la-eval/ASVspoof2021_LA_eval',
    '/kaggle/input/datasets/simontrann/asvspoof2021-la-eval',
    # Pattern A Fallback
    '/kaggle/input/asvspoof2021-la-eval/ASVspoof2021_LA_eval/flac',
)

LABELS_FILE = resolve_path(
    # Verified Candidate for mohammedabdeldayem mount
    '/kaggle/input/datasets/mohammedabdeldayem/avsspoof-2021/LA-keys-full/LA/CM/trial_metadata.txt',
    '/kaggle/input/datasets/mohammedabdeldayem/avsspoof-2021/trial_metadata.txt',
    '/kaggle/input/datasets/mohammedabdeldayem/avsspoof-2021/LA/CM/trial_metadata.txt',
    # Pattern A Fallback
    '/kaggle/input/asvspoof-2021-dataset/LA-keys-full/LA/CM/trial_metadata.txt',
)

CKPT_PATH = resolve_path(
    # Verified Candidate for pushkarprabhath mount
    '/kaggle/input/datasets/pushkarprabhath/phase15trackaoutput/champion_wavlm_best.pt',
    # Pattern A Fallback
    '/kaggle/input/phase15trackaoutput/champion_wavlm_best.pt',
)

log(f"AUDIO_DIR:    {AUDIO_DIR}")
log(f"LABELS_FILE:  {LABELS_FILE}")
log(f"CKPT_PATH:    {CKPT_PATH}")

log("Checking file availability...")
try:
    all_entries = os.listdir(AUDIO_DIR)
    nf = sum(1 for f in all_entries if f.endswith('.flac'))
    nw = sum(1 for f in all_entries if f.endswith('.wav'))
    log(f"Audio found: {nf} .flac, {nw} .wav")
except Exception as e:
    log(f"ERROR: {e}")
    raise

log("Verifying labels...")
with open(LABELS_FILE, 'r') as f:
    log(f"Sample: {repr(f.readline().strip())}")

log(f"Checkpoint size: {os.path.getsize(CKPT_PATH)/1e6:.1f} MB")
log("=== ALL COORDINATES VERIFIED. Starting Cell 2. ===")
"""

# --- CELL 2: ARCHITECTURE (SAME AS V9) ---
code_2 = r"""import torch, torch.nn as nn, torch.nn.functional as F, torchaudio
import numpy as np, json, os
from transformers import WavLMModel, Wav2Vec2FeatureExtractor
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import Dataset, DataLoader

log("Imports done.")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGET_SR = 16000; CLIP_SAMPLES = 64000; BATCH_SIZE = 32

class AttentionPooling(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.attention = nn.Linear(d_model, 1)
    def forward(self, h):
        w = torch.softmax(self.attention(h), dim=1)
        return (h * w).sum(dim=1)

class WavLMDeepfakeDetectorV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = WavLMModel.from_pretrained("microsoft/wavlm-base-plus", output_hidden_states=True)
        for p in self.encoder.parameters(): p.requires_grad = False
        self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        self.attn_pool = AttentionPooling(768)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64),  nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        with torch.no_grad():
            out = self.encoder(x)
            hidden = torch.stack(out.hidden_states[1:], dim=1)
        w = torch.softmax(self.layer_weights, dim=0)
        wtd = (hidden * w.view(1, 12, 1, 1)).sum(dim=1)
        return self.classifier(self.attn_pool(wtd)).squeeze(-1)

model = WavLMDeepfakeDetectorV2().to(device)
log(f"Model ready on {device}")
"""

# --- CELL 3: LOAD CHECKPOINT (SAME AS V9) ---
code_3 = r"""def normalize_state_dict(sd, model):
    mk, ck = set(model.state_dict().keys()), set(sd.keys())
    if len(mk & ck) > len(mk) * 0.9: return sd
    T = 'layer_weights'
    for k in sorted(ck):
        if k.endswith(T):
            p = k[:-len(T)]
            s = {i[len(p):]: v for i, v in sd.items() if i.startswith(p)}
            if len(set(s.keys()) & mk) > len(mk) * 0.9: return s
    for p in ['module.', 'model.', 'encoder.', 'wavlm.', 'backbone.']:
        s = {i[len(p):]: v for i, v in sd.items() if i.startswith(p)}
        if len(set(s.keys()) & mk) > len(mk) * 0.5: return s
    raise RuntimeError("Model key mismatch.")

log(f"Loading checkpoint: {CKPT_PATH}")
raw = torch.load(CKPT_PATH, map_location=device)
model.load_state_dict(normalize_state_dict(raw, model), strict=False)
model.eval(); log("Checkpoint loaded.")
"""

# --- CELL 4: PARSE LABELS (SAME AS V9) ---
code_4 = r"""log(f"Parsing labels: {LABELS_FILE}")
labels_dict, att_dict = {}, {}
with open(LABELS_FILE, 'r') as f:
    for line in f:
        p = line.strip().split()
        if len(p) < 5: continue
        uid, att, key = p[0], p[3], p[4]
        labels_dict[uid] = 0 if key.lower() == 'bonafide' else 1
        att_dict[uid] = att
log(f"Loaded {len(labels_dict):,} labels.")
"""

# --- CELL 5: MANIFEST (SAME AS V9) ---
code_5 = r"""log("Building manifest...")
matched = []
files = os.listdir(AUDIO_DIR)
for i, f in enumerate(files):
    if f.endswith('.flac'):
        uid = f.replace('.flac','')
        uid_c = '_'.join(uid.split('_')[:3])
        if uid_c in labels_dict:
            matched.append({'path':os.path.join(AUDIO_DIR, f), 'uid':uid_c, 'label':labels_dict[uid_c]})
    if (i+1)%20000 == 0: log(f"  Processed {i+1} files...")
log(f"Matched: {len(matched):,} files.")
if not matched: raise RuntimeError("Zero matches.")
"""

# --- CELL 6: INFERENCE (SAME AS V9) ---
code_6 = r"""log("Starting Inference progress updates every 200 batches...")
fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
class ASVDS(Dataset):
    def __init__(self, items, fe): self.items, self.fe = items, fe
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        it = self.items[idx]
        try:
            w, sr = torchaudio.load(it['path'])
            if w.shape[0]>1: w = w.mean(0, keepdim=True)
            w = w.squeeze(0)
            if sr != 16000: w = torchaudio.functional.resample(w, sr, 16000)
            n = len(w)
            if n>=64000: w = w[(n-64000)//2 : (n-64000)//2+64000]
            else: w = F.pad(w, (0, 64000-n))
            iv = self.fe(w.numpy(), sampling_rate=16000, return_tensors='pt', padding=False).input_values.squeeze(0)
            return iv, it['label']
        except: return torch.zeros(64000), it['label']

loader = DataLoader(ASVDS(matched, fe), batch_size=32, num_workers=4)
sc, lb = [], []
for i, (bx, bl) in enumerate(loader):
    logits = model(bx.to(device))
    sc.extend(torch.sigmoid(logits).cpu().tolist()); lb.extend(bl.tolist())
    if (i+1)%200 == 0: log(f"  Batch {i+1}/{len(loader)} complete.")
log("Inference complete.")
"""

# --- CELL 7: SCORING (SAME AS V9) ---
code_7 = r"""from sklearn.metrics import roc_auc_score, roc_curve
s_arr, l_arr = np.array(sc), np.array(lb)
f, t, _ = roc_curve(l_arr, s_arr, pos_label=1); fn = 1-t
eer = float((f[np.argmin(np.abs(f-fn))] + fn[np.argmin(np.abs(f-fn))]) / 2) * 100
log(f"\n=== FINAL RESULTS ===\n  EER: {eer:.4f}%\n  AUC: {roc_auc_score(l_arr, s_arr):.6f}")

os.makedirs('/kaggle/working/phase15_cross', exist_ok=True)
with open('/kaggle/working/phase15_cross/cross_dataset_results.json','w') as f:
    json.dump({'eer':eer, 'auc':roc_auc_score(l_arr, s_arr)}, f, indent=2)
log("Results saved to /kaggle/working/phase15_cross/")
"""

nb.cells = [
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_code_cell(code_6),
    nbf.v4.new_code_cell(code_7)
]

with open('notebooks/KAGGLE_PHASE15_CROSSDATASET.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Generated Version 10.1 / Track C (Ultra-Sniper Fixed).")
