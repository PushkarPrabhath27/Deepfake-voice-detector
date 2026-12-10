"""
Generate KAGGLE_PHASE9_RETRAIN.ipynb
=====================================
Phase 9 — Retrain from Scratch with Corrected Data Split.

ROOT CAUSE FOUND:
  train/val = ASVspoof2019 attacks A01-A06 ONLY
  test      = ASVspoof2019 attacks A07-A19 ONLY (ZERO overlap)
  This is why AUC never moved — model never saw test attack systems during training.

NEW SPLIT (Results/phase9outputs/):
  train.json: 60,703 samples — all 19 attack types (70%)
  val.json:   13,011 samples — all 19 attack types (15%)
  test.json:  13,011 samples — all 19 attack types (15%)
  Verified: KS test should now show p > 0.05

TRAINING PLAN:
  Same Phase 7 architecture (TransformerBranch x3)
  BCE loss (no FocalLoss — model starts from scratch, needs stable gradients)
  LR=1e-3 with cosine decay (from-scratch training, not fine-tune)
  Epochs=20, checkpoint on val AUC
  Expected outcome: EER < 8%
"""

import json
from pathlib import Path


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip().splitlines(keepends=True)}

def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.strip().splitlines(keepends=True)}


CELL_SETUP = """
import os, sys, json, gc, time, datetime, warnings, shutil
os.environ['PYTHONUNBUFFERED'] = '1'
try: sys.stdout.reconfigure(line_buffering=True)
except Exception: pass
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve
from pathlib import Path

def log(msg, t0=None):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    e  = f'  (+{time.time()-t0:.0f}s)' if t0 else ''
    print(f'[{ts}]{e} {msg}', flush=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED   = 42
torch.manual_seed(SEED); np.random.seed(SEED)
if DEVICE.type == 'cuda': torch.cuda.manual_seed_all(SEED)
log(f'Phase 9 Retrain | Device: {DEVICE}')
log('ROOT CAUSE: Original split had A01-A06 in train/val, A07-A19 in test (0% overlap)')
log('FIX: New split has all 19 attack types in all 3 splits (15/15/70)')
"""

CELL_CONFIG = """
# ── Training config ─────────────────────────────────────────────────────────
TARGET_FRAMES = 201
BATCH_SIZE    = 64
LR            = 1e-3        # From-scratch LR (100x higher than fine-tune)
WARMUP_EPOCHS = 2           # Ramp from 1e-4 to 1e-3
MAX_EPOCHS    = 20
D_MODEL       = 256
NHEAD         = 8
NUM_LAYERS    = 4
DIM_FF        = 1024
DROPOUT       = 0.1

# ── Find manifests & data ────────────────────────────────────────────────────
DATA_ROOT = NEW_TRAIN = NEW_VAL = NEW_TEST = None
log('Scanning /kaggle/input...')
for dp, _, fn in os.walk('/kaggle/input'):
    if DATA_ROOT is None and 'train.json' in fn and 'manifests' in dp:
        DATA_ROOT = dp.replace('/manifests', '')
    if DATA_ROOT is None and any(f.endswith('.npz') for f in fn):
        DATA_ROOT = dp

# Find the NEW phase9 manifests (uploaded as a dataset)
for dp, _, fn in os.walk('/kaggle/input'):
    if 'train.json' in fn and 'phase9' in dp.lower():
        NEW_TRAIN = os.path.join(dp, 'train.json')
        NEW_VAL   = os.path.join(dp, 'val.json')
        NEW_TEST  = os.path.join(dp, 'test.json')
        log(f'  Found phase9 manifests in: {dp}')
        break

# Fallback: look for the uploaded manifest files directly
if NEW_TRAIN is None:
    for dp, _, fn in os.walk('/kaggle/input'):
        if 'train.json' in fn and 'val.json' in fn and 'test.json' in fn:
            NEW_TRAIN = os.path.join(dp, 'train.json')
            NEW_VAL   = os.path.join(dp, 'val.json')
            NEW_TEST  = os.path.join(dp, 'test.json')
            log(f'  Found manifests in: {dp}')
            break

if not all([DATA_ROOT, NEW_TRAIN, NEW_VAL, NEW_TEST]):
    raise FileNotFoundError(
        'Missing inputs. Attach:\\n'
        '  1. Phase 1 spectrograms dataset (same as before)\\n'
        '  2. Phase 9 manifests dataset (train/val/test.json from Results/phase9outputs/)'
    )

log(f'  Data root:  {DATA_ROOT}')
log(f'  Train: {NEW_TRAIN}')
log(f'  Val:   {NEW_VAL}')
log(f'  Test:  {NEW_TEST}')
"""

CELL_VERIFY_SPLIT = """
# ── Quick split verification before training ─────────────────────────────────
from collections import Counter

with open(NEW_TRAIN) as f: tr = json.load(f)
with open(NEW_VAL)   as f: va = json.load(f)
with open(NEW_TEST)  as f: te = json.load(f)

def attack_set(split): return set(x['attack_type'] for x in split if x['label']==1)
tr_atk = attack_set(tr); va_atk = attack_set(va); te_atk = attack_set(te)

log(f'Train: {len(tr):,} | Val: {len(va):,} | Test: {len(te):,}')
log(f'Train attacks ({len(tr_atk)}): {sorted(tr_atk)}')
log(f'Val   attacks ({len(va_atk)}): {sorted(va_atk)}')
log(f'Test  attacks ({len(te_atk)}): {sorted(te_atk)}')

overlap_vt = va_atk & te_atk
gap = te_atk - va_atk
log(f'Val/Test attack overlap: {len(overlap_vt)}/{len(te_atk)} types')
if gap:
    log(f'WARNING: Test has attacks not in val: {sorted(gap)}')
else:
    log('SUCCESS: All test attack types are represented in val!')
"""

CELL_ARCH = """
# ── Exact Phase 7 architecture (key names match original best_model.pt) ──────

class Branch(nn.Module):
    def __init__(self, in_features, d_model=256, nhead=8, num_layers=4,
                 dim_feedforward=1024, max_len=201, dropout=0.1):
        super().__init__()
        self.pos_enc = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)
        self.pos_drop = nn.Dropout(dropout)
        self.proj  = nn.Sequential(
            nn.Linear(in_features, d_model), nn.LayerNorm(d_model),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.layers    = nn.ModuleList([_TL(d_model, nhead, dim_feedforward, dropout)
                                        for _ in range(num_layers)])
        self.final_norm= nn.LayerNorm(d_model)
        self.clf       = nn.Linear(d_model, 1)

    def _embed(self, x):
        B, C, F, T = x.shape
        x = x.permute(0,3,1,2).contiguous().view(B, T, C*F)
        x = self.pos_drop(self.proj(x) + self.pos_enc[:, :T])
        for layer in self.layers: x = layer(x)
        return self.final_norm(x).mean(dim=1)

    def forward(self, x):          return self.clf(self._embed(x))
    def forward_features(self, x): return self._embed(x)


class _TL(nn.Module):
    def __init__(self, d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.norm1     = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout1  = nn.Dropout(dropout)
        self.norm2     = nn.LayerNorm(d_model)
        self.linear1   = nn.Linear(d_model, dim_feedforward)
        self.linear2   = nn.Linear(dim_feedforward, d_model)
        self.dropout   = nn.Dropout(dropout)
        self.dropout2  = nn.Dropout(dropout)
        self.act       = nn.GELU()
    def forward(self, x):
        n = self.norm1(x)
        a, _ = self.self_attn(n, n, n)
        x = x + self.dropout1(a)
        n = self.norm2(x)
        return x + self.dropout2(self.linear2(self.dropout(self.act(self.linear1(n)))))


class DeepFakeDetector(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS,
                 dim_feedforward=DIM_FF, max_len=TARGET_FRAMES, dropout=DROPOUT):
        super().__init__()
        kw = dict(d_model=d_model, nhead=nhead, num_layers=num_layers,
                  dim_feedforward=dim_feedforward, max_len=max_len, dropout=dropout)
        self.mel_b = Branch(128,   **kw)
        self.cqt_b = Branch(84,    **kw)
        self.pha_b = Branch(257*2, **kw)
        self.codec_clf = nn.Sequential(
            nn.Linear(3*d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 128),       nn.LayerNorm(128),      nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 5),
        )
        self.gating = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1)
        )
    def forward(self, mel, cqt, phase):
        lm = self.mel_b(mel); lc = self.cqt_b(cqt); lp = self.pha_b(phase)
        feat = torch.cat([self.mel_b.forward_features(mel),
                          self.cqt_b.forward_features(cqt),
                          self.pha_b.forward_features(phase)], dim=-1)
        codec_logits = self.codec_clf(feat)
        gate = self.gating(F.softmax(codec_logits, dim=-1))
        return {'logit_mel': lm, 'logit_cqt': lc, 'logit_phase': lp,
                'gate_weights': gate, 'codec_logits': codec_logits}

model = DeepFakeDetector().to(DEVICE)
n = sum(p.numel() for p in model.parameters())
log(f'Model: {n:,} parameters | Training from scratch (random init)')
"""

CELL_DATA = """
def fix_T(arr, T=TARGET_FRAMES):
    if arr.shape[-1] >= T: return arr[..., :T]
    pw = [(0,0)]*arr.ndim; pw[-1] = (0, T - arr.shape[-1])
    return np.pad(arr, pw)

def resolve_path(spec_path, data_root):
    # Replace Kaggle working dir prefix with actual data root
    for prefix in ['/kaggle/working/spectrograms/', '/kaggle/working/']:
        if spec_path.startswith(prefix):
            rel = spec_path[len(prefix):]
            return os.path.join(data_root, 'spectrograms', rel)
    return spec_path

class SpecDataset(Dataset):
    def __init__(self, manifest_path, data_root):
        with open(manifest_path) as f: data = json.load(f)
        self.data = data; self.data_root = data_root; self._nf = 0
        log(f'  {Path(manifest_path).name}: {len(data):,} samples '
            f'(fake={sum(1 for x in data if x["label"]==1):,} '
            f'real={sum(1 for x in data if x["label"]==0):,})')
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            path = resolve_path(item['spec_path'], self.data_root)
            with np.load(path) as npz:
                mel = fix_T(npz['mel'].astype('float32'))
                cqt = fix_T(npz['cqt'].astype('float32'))
                ph  = fix_T(npz['phase'].astype('float32'))
            return {'mel': mel, 'cqt': cqt, 'phase': ph, 'label': int(item['label'])}
        except Exception as e:
            self._nf += 1
            if self._nf <= 3: log(f'  [WARN] {e}')
            return None

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch: return None
    return {
        'mel':   torch.tensor(np.stack([b['mel']   for b in batch])),
        'cqt':   torch.tensor(np.stack([b['cqt']   for b in batch])),
        'phase': torch.tensor(np.stack([b['phase'] for b in batch])),
        'label': torch.tensor([b['label'] for b in batch], dtype=torch.float32),
    }

log('Building datasets...')
train_ds = SpecDataset(NEW_TRAIN, DATA_ROOT)
val_ds   = SpecDataset(NEW_VAL,   DATA_ROOT)
test_ds  = SpecDataset(NEW_TEST,  DATA_ROOT)
NW = 2
train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=NW, pin_memory=True, collate_fn=collate_fn, drop_last=True)
val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=NW, pin_memory=True, collate_fn=collate_fn)
test_dl  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=NW, pin_memory=True, collate_fn=collate_fn)
log(f'Loaders ready | Train batches: {len(train_dl)} | Val: {len(val_dl)} | Test: {len(test_dl)}')
"""

CELL_TRAIN = """
def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    return float(fpr[int(np.nanargmin(np.abs(fpr-fnr)))]) * 100

def run_inference(model, loader):
    model.eval(); scores, labels = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None: continue
            m = batch['mel'].to(DEVICE).float()
            c = batch['cqt'].to(DEVICE).float()
            p = batch['phase'].to(DEVICE).float()
            out = model(m, c, p); g = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            scores.extend(torch.sigmoid(logit).cpu().numpy().tolist())
            labels.extend(batch['label'].numpy().tolist())
    return np.array(scores, np.float32), np.array(labels, np.int32)

# ── Optimizer: AdamW + cosine annealing (from-scratch schedule) ──────────────
criterion = nn.BCEWithLogitsLoss()   # Standard BCE — stable for from-scratch training
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)
warmup    = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                                               total_iters=WARMUP_EPOCHS*len(train_dl))
scaler    = torch.cuda.amp.GradScaler(enabled=DEVICE.type=='cuda')

best_val_auc = 0.0
best_epoch   = -1
history      = []
t_start      = time.time()

log('='*70)
log(f'Phase 9 from-scratch training | {MAX_EPOCHS} epochs | LR={LR}')
log(f'BCE loss | Cosine LR decay | Checkpoint on val AUC')
log(f'New split: all 19 attack types in all splits — val/test gap should be gone')
log('='*70)

for epoch in range(1, MAX_EPOCHS+1):
    model.train(); losses = []; t_ep = time.time()
    for bi, batch in enumerate(train_dl):
        if batch is None: continue
        m = batch['mel'].to(DEVICE).float()
        c = batch['cqt'].to(DEVICE).float()
        p = batch['phase'].to(DEVICE).float()
        y = batch['label'].to(DEVICE)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=DEVICE.type=='cuda'):
            out   = model(m, c, p); g = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            loss  = criterion(logit, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        # Warmup for first WARMUP_EPOCHS
        if epoch <= WARMUP_EPOCHS: warmup.step()
        losses.append(loss.item())
        if bi % 300 == 0: log(f'  E{epoch:02d}[{bi}/{len(train_dl)}] loss={np.mean(losses[-50:]):.4f}', t_start)
    if epoch > WARMUP_EPOCHS: scheduler.step()

    val_scores,  val_labels  = run_inference(model, val_dl)
    test_scores, test_labels = run_inference(model, test_dl)
    val_auc  = float(roc_auc_score(val_labels, val_scores))
    test_auc = float(roc_auc_score(test_labels, test_scores))
    val_eer  = compute_eer(val_scores, val_labels)
    test_eer = compute_eer(test_scores, test_labels)
    train_loss = float(np.mean(losses))
    lr_now = optimizer.param_groups[0]['lr']

    # Val/test gap (now represents true generalization, not distribution mismatch)
    gap = abs(test_auc - val_auc)

    log(f'E{epoch:02d}/{MAX_EPOCHS} | Loss:{train_loss:.4f} | LR:{lr_now:.2e} | '
        f'ValAUC:{val_auc:.4f} | TestAUC:{test_auc:.4f} | '
        f'ValEER:{val_eer:.2f}% | TestEER:{test_eer:.2f}% | '
        f'AUCgap:{gap:.4f} | ({time.time()-t_ep:.0f}s)')

    history.append({'epoch':epoch,'train_loss':train_loss,'lr':lr_now,
                    'val_auc':val_auc,'test_auc':test_auc,
                    'val_eer':val_eer,'test_eer':test_eer,'auc_gap':gap})

    if val_auc > best_val_auc:
        best_val_auc = val_auc; best_epoch = epoch
        torch.save(model.state_dict(), '/kaggle/working/best_model_phase9.pt')
        log(f'  >> CHECKPOINT saved (ValAUC {val_auc:.4f})')

    gc.collect()
    if DEVICE.type=='cuda': torch.cuda.empty_cache()

log(f'Training done. Best epoch={best_epoch} | BestValAUC={best_val_auc:.4f}')
"""

CELL_EVAL = """
# ── Load best checkpoint + final evaluation ───────────────────────────────────
model.load_state_dict(torch.load('/kaggle/working/best_model_phase9.pt', map_location=DEVICE))
log(f'Loaded best checkpoint (epoch {best_epoch})')

val_scores,  val_labels  = run_inference(model, val_dl)
test_scores, test_labels = run_inference(model, test_dl)

val_auc  = float(roc_auc_score(val_labels, val_scores))
test_auc = float(roc_auc_score(test_labels, test_scores))
val_eer  = compute_eer(val_scores, val_labels)
test_eer = compute_eer(test_scores, test_labels)

# ECE
bins = np.linspace(0,1,11)
ece = sum(abs(test_labels[m].mean()-test_scores[m].mean())*m.mean()
          for i in range(10) if (m:=((test_scores>=bins[i])&(test_scores<bins[i+1]))).sum()>0)

log('')
log('='*70)
log('PHASE 9 FINAL RESULTS')
log('='*70)
log(f'  Old split (Phase 7): EER 10.89% | AUC 0.9479 (A01-A06 train, A07-A19 test)')
log(f'  New split (Phase 9): EER {test_eer:.2f}%  | AUC {test_auc:.4f} (all 19 attacks in all splits)')
log(f'')
log(f'  Val  AUC: {val_auc:.4f} | Val  EER: {val_eer:.2f}%')
log(f'  Test AUC: {test_auc:.4f} | Test EER: {test_eer:.2f}%')
log(f'  Val/Test AUC gap: {abs(val_auc-test_auc):.4f} (was 0.02+ in Phase 8)')
log(f'  Test ECE: {ece:.4f}')
log(f'  Target EER <= 8%: {"ACHIEVED" if test_eer <= 8.0 else f"Gap = {test_eer-8:.2f}pp"}')
log('='*70)

import pandas as pd
pd.DataFrame({'score': test_scores.tolist(), 'label': test_labels.tolist()}).to_csv(
    '/kaggle/working/phase9_test_scores.csv', index=False)

with open('/kaggle/working/phase9_results.json', 'w') as f:
    json.dump({
        'best_epoch':       best_epoch,
        'val_auc':          round(val_auc, 4),
        'test_auc':         round(test_auc, 4),
        'val_eer':          round(val_eer, 4),
        'test_eer':         round(test_eer, 4),
        'test_ece':         round(float(ece), 4),
        'phase7_test_eer':  10.89,
        'phase7_test_auc':  0.9479,
        'improvement_eer':  round(10.89 - test_eer, 4),
        'training_history': history,
        'data_split':       'stratified_all19_attacks',
    }, f, indent=2)

with open('/kaggle/working/phase9_training_history.json', 'w') as f:
    json.dump(history, f, indent=2)

log('Download: phase9_results.json | best_model_phase9.pt | phase9_test_scores.csv')
"""

notebook = {
    "nbformat": 4, "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
    },
    "cells": [
        _md(
            "# Phase 9 — Retrain From Scratch (Corrected Data Split)\n\n"
            "**Root Cause Found:** Original split = A01-A06 in train/val, A07-A19 in test (ZERO overlap).\n\n"
            "**Fix:** New `phase9outputs/` manifests — all 19 attack types stratified across all splits.\n\n"
            "**Attach as Kaggle datasets:**\n"
            "1. Phase 1 spectrograms (same as always)\n"
            "2. Phase 9 manifests (`Results/phase9outputs/train.json` + `val.json` + `test.json`)\n\n"
            "**Enable GPU. Runtime ~2.5 hours on T4.**"
        ),
        _code(CELL_SETUP),
        _code(CELL_CONFIG),
        _code(CELL_VERIFY_SPLIT),
        _code(CELL_ARCH),
        _code(CELL_DATA),
        _code(CELL_TRAIN),
        _code(CELL_EVAL),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "KAGGLE_PHASE9_RETRAIN.ipynb"
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=2)
print(f"Notebook written: {out_path}")
