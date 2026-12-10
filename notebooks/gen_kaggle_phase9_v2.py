"""
Generate KAGGLE_PHASE9_RETRAIN_V2.ipynb
========================================
Complete self-contained notebook. Every class is defined in a single cell.
Fixes:
  1. Branch not defined error — all classes in ONE cell
  2. DATA_ROOT detection — hardcoded correction after auto-detect
  3. Class imbalance — pos_weight = n_real/n_fake
  4. Double forward pass — features computed once
  5. SequentialLR — no scheduler conflict
"""

import json
from pathlib import Path


def _code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.strip().splitlines(keepends=True)}

def _md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.strip().splitlines(keepends=True)}


# ─────────────────────────────────────────────────────────────────────────────
# CELL 1: Imports + setup
# ─────────────────────────────────────────────────────────────────────────────
CELL1 = """
import os, sys, json, gc, time, datetime, warnings
os.environ['PYTHONUNBUFFERED'] = '1'
try: sys.stdout.reconfigure(line_buffering=True)
except Exception: pass
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

def log(msg, t0=None):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    e  = f'  (+{time.time()-t0:.0f}s)' if t0 else ''
    print(f'[{ts}]{e} {msg}', flush=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42); np.random.seed(42)
if DEVICE.type == 'cuda': torch.cuda.manual_seed_all(42)
log(f'Phase 9 Retrain v2 | Device: {DEVICE}')
log('Fixes: class imbalance + double forward pass + single scheduler')
"""

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2: Config + path auto-detection with DATA_ROOT fix
# ─────────────────────────────────────────────────────────────────────────────
CELL2 = """
TARGET_FRAMES = 201
BATCH_SIZE    = 64
MAX_EPOCHS    = 20
WARMUP_EPOCHS = 2

# ── Auto-detect manifests and spectrograms ───────────────────────────────────
DATA_ROOT = NEW_TRAIN = NEW_VAL = NEW_TEST = None
log('Scanning /kaggle/input...')

for dp, dirs, fn in os.walk('/kaggle/input'):
    # Find phase9 manifests (train + val + test JSON together)
    if NEW_TRAIN is None and 'train.json' in fn and 'val.json' in fn and 'test.json' in fn:
        NEW_TRAIN = os.path.join(dp, 'train.json')
        NEW_VAL   = os.path.join(dp, 'val.json')
        NEW_TEST  = os.path.join(dp, 'test.json')
        log(f'  Manifests: {dp}')

log(f'  Train: {NEW_TRAIN}')
log(f'  Val:   {NEW_VAL}')
log(f'  Test:  {NEW_TEST}')

if not all([NEW_TRAIN, NEW_VAL, NEW_TEST]):
    raise FileNotFoundError('Could not find train/val/test.json — attach phase9 manifests dataset')

# ── Find spectrogram root by resolving a known path ──────────────────────────
_sample_path = json.load(open(NEW_TRAIN))[0]['spec_path']  # e.g. /kaggle/working/spectrograms/train/XXXX.npz
_rel         = _sample_path.replace('/kaggle/working/', '')  # spectrograms/train/XXXX.npz
_rel_parts   = _rel.split('/')                               # ['spectrograms', 'train', 'XXXX.npz']

# Walk input dirs to find a directory that contains this spectrogram
log('Locating spectrogram root...')
for dp, dirs, fn in os.walk('/kaggle/input'):
    # Look for a directory that contains the 'spectrograms' subdirectory
    if 'spectrograms' in dirs:
        candidate = os.path.join(dp, _rel)
        if os.path.exists(candidate):
            DATA_ROOT = dp
            log(f'  DATA_ROOT found: {DATA_ROOT}')
            break

if DATA_ROOT is None:
    # Brute-force: find the actual .npz file and work backwards
    _filename = _rel_parts[-1]
    for dp, dirs, fn in os.walk('/kaggle/input'):
        if _filename in fn:
            # dp contains the file, DATA_ROOT is dp minus the relative path subdirs
            # e.g. dp = /kaggle/.../deepfake_phase1_data/spectrograms/train
            #      rel sub-path = spectrograms/train
            full = os.path.join(dp, _filename)
            # Strip the last 2 parts (spectrograms/split) from dp to get DATA_ROOT
            DATA_ROOT = str(Path(dp).parent.parent)
            log(f'  DATA_ROOT (brute-force): {DATA_ROOT}')
            break

if DATA_ROOT is None:
    raise FileNotFoundError('Cannot find spectrogram files. Check that Phase 1 dataset is attached.')

# Final verification
_test_path = os.path.join(DATA_ROOT, _rel)
log(f'  Test path: {_test_path}')
log(f'  File exists: {os.path.exists(_test_path)}')
if not os.path.exists(_test_path):
    raise FileNotFoundError(f'Spectrogram not found at {_test_path}')
log('Path resolution verified.')
"""

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3: Complete model definition (ALL classes in ONE cell — no NameError)
# ─────────────────────────────────────────────────────────────────────────────
CELL3 = """
# ══════════════════════════════════════════════════════════════════════════════
# COMPLETE MODEL — all classes in this single cell to avoid NameError
# ══════════════════════════════════════════════════════════════════════════════

class _TL(nn.Module):
    \"\"\"Pre-norm Transformer layer with named linear1/linear2 (matches checkpoint).\"\"\"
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


class Branch(nn.Module):
    \"\"\"Single-view spectrogram branch.\"\"\"
    def __init__(self, in_features, d_model=256, nhead=8, num_layers=4,
                 dim_feedforward=1024, max_len=201, dropout=0.1):
        super().__init__()
        self.pos_enc  = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)
        self.pos_drop = nn.Dropout(dropout)
        self.proj     = nn.Sequential(
            nn.Linear(in_features, d_model), nn.LayerNorm(d_model),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.layers    = nn.ModuleList([
            _TL(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.clf        = nn.Linear(d_model, 1)

    def forward_features(self, x):
        \"\"\"[B,C,F,T] -> [B, d_model] pooled features. Called ONCE per forward.\"\"\"
        B, C, F, T = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T, C * F)
        x = self.pos_drop(self.proj(x) + self.pos_enc[:, :T])
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x).mean(dim=1)   # [B, d_model]

    def forward(self, x):
        return self.clf(self.forward_features(x))   # not used in main forward


class DeepFakeDetector(nn.Module):
    \"\"\"
    Phase 9 architecture — identical to Phase 7 but with fixed forward():
      OLD (buggy): self.mel_b(mel) runs full pass, then self.mel_b.forward_features(mel)
                   runs AGAIN = 2x computation, 2x gradient, training instability.
      NEW (fixed): forward_features() called ONCE, clf() applied to cached result.
    \"\"\"
    def __init__(self, d_model=256, nhead=8, num_layers=4,
                 dim_ff=1024, max_len=TARGET_FRAMES, dropout=0.1):
        super().__init__()
        kw = dict(d_model=d_model, nhead=nhead, num_layers=num_layers,
                  dim_feedforward=dim_ff, max_len=max_len, dropout=dropout)
        self.mel_b = Branch(128,   **kw)   # mel: 1 channel × 128 freq bins
        self.cqt_b = Branch(84,    **kw)   # cqt: 1 channel × 84 freq bins
        self.pha_b = Branch(514,   **kw)   # phase: 2 channels × 257 freq bins = 514

        self.codec_clf = nn.Sequential(
            nn.Linear(3 * d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 128),          nn.LayerNorm(128),     nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 5),
        )
        self.gating = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1)
        )

    def forward(self, mel, cqt, phase):
        # Each branch runs EXACTLY ONCE
        feat_m = self.mel_b.forward_features(mel)    # [B, 256]
        feat_c = self.cqt_b.forward_features(cqt)    # [B, 256]
        feat_p = self.pha_b.forward_features(phase)  # [B, 256]

        lm = self.mel_b.clf(feat_m)   # [B, 1]
        lc = self.cqt_b.clf(feat_c)   # [B, 1]
        lp = self.pha_b.clf(feat_p)   # [B, 1]

        feat_cat     = torch.cat([feat_m, feat_c, feat_p], dim=-1)  # [B, 768]
        codec_logits = self.codec_clf(feat_cat)                      # [B, 5]
        gate         = self.gating(F.softmax(codec_logits, dim=-1))  # [B, 3]

        return {'logit_mel': lm, 'logit_cqt': lc, 'logit_phase': lp,
                'gate_weights': gate, 'codec_logits': codec_logits}


model = DeepFakeDetector().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
log(f'Model: {n_params:,} params | Single forward pass | All 19 attack types in split')
"""

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4: Dataset + DataLoaders
# ─────────────────────────────────────────────────────────────────────────────
CELL4 = """
def fix_T(arr, T=TARGET_FRAMES):
    if arr.shape[-1] >= T: return arr[..., :T]
    pw = [(0, 0)] * arr.ndim; pw[-1] = (0, T - arr.shape[-1])
    return np.pad(arr, pw)

def resolve_path(spec_path, data_root):
    \"\"\"Convert /kaggle/working/... path to actual Kaggle input path.\"\"\"
    if spec_path.startswith('/kaggle/working/'):
        rel = spec_path[len('/kaggle/working/'):]
        return data_root + '/' + rel
    return spec_path

class SpecDataset(Dataset):
    def __init__(self, manifest_path, data_root):
        with open(manifest_path) as f: data = json.load(f)
        self.data = data; self.data_root = data_root; self._nf = 0
        n_fake = sum(1 for x in data if x['label'] == 1)
        n_real = sum(1 for x in data if x['label'] == 0)
        log(f'  {Path(manifest_path).name}: {len(data):,} (fake={n_fake:,} real={n_real:,})')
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
train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=NW, pin_memory=True,
                      collate_fn=collate_fn, drop_last=True)
val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=NW, pin_memory=True,
                      collate_fn=collate_fn)
test_dl  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=NW, pin_memory=True,
                      collate_fn=collate_fn)
log(f'Loaders | Train: {len(train_dl)} batches | Val: {len(val_dl)} | Test: {len(test_dl)}')
"""

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5: Training loop — class-balanced BCE + SequentialLR
# ─────────────────────────────────────────────────────────────────────────────
CELL5 = """
# ── Class balance correction ─────────────────────────────────────────────────
_tr_data  = json.load(open(NEW_TRAIN))
n_fake    = sum(1 for x in _tr_data if x['label'] == 1)
n_real    = sum(1 for x in _tr_data if x['label'] == 0)
pos_w     = n_real / n_fake   # ~0.114 — balances gradient from majority fake class
log(f'Class balance: {n_fake:,} fake | {n_real:,} real | ratio {n_fake/n_real:.1f}:1')
log(f'pos_weight={pos_w:.4f} → real class loss weighted {1/pos_w:.1f}x to compensate imbalance')

# ── Loss, optimizer, scheduler ───────────────────────────────────────────────
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]).to(DEVICE))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                         total_iters=WARMUP_EPOCHS)
cosine_sched = CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS - WARMUP_EPOCHS, eta_min=1e-5)
scheduler    = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                             milestones=[WARMUP_EPOCHS])
scaler       = torch.cuda.amp.GradScaler(enabled=DEVICE.type == 'cuda')

# ── Helpers ──────────────────────────────────────────────────────────────────
def compute_eer(scores, labels):
    try:
        fpr, tpr, _ = roc_curve(labels, scores)
        fnr  = 1 - tpr
        idx  = int(np.nanargmin(np.abs(fpr - fnr)))
        return float(fpr[idx]) * 100
    except Exception:
        return float('nan')

def run_inference(mdl, loader):
    mdl.eval(); all_s, all_l = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None: continue
            m = batch['mel'].to(DEVICE).float()
            c = batch['cqt'].to(DEVICE).float()
            p = batch['phase'].to(DEVICE).float()
            out = mdl(m, c, p); g = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            all_s.extend(torch.sigmoid(logit).cpu().numpy().tolist())
            all_l.extend(batch['label'].numpy().tolist())
    return np.array(all_s, np.float32), np.array(all_l, np.int32)

# ── Training loop ────────────────────────────────────────────────────────────
best_val_auc = 0.0; best_epoch = -1; history = []; t_start = time.time()
log('='*70)
log(f'Training | {MAX_EPOCHS} epochs | BCE+pos_weight | SequentialLR | Single forward pass')
log('='*70)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train(); losses = []; diag_logits = []; t_ep = time.time()

    for bi, batch in enumerate(train_dl):
        if batch is None: continue
        m = batch['mel'].to(DEVICE).float()
        c = batch['cqt'].to(DEVICE).float()
        p = batch['phase'].to(DEVICE).float()
        y = batch['label'].to(DEVICE)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=DEVICE.type == 'cuda'):
            out   = model(m, c, p); g = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            loss  = criterion(logit, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        losses.append(loss.item())
        if epoch == 1 and bi < 30:
            diag_logits.extend(logit.detach().float().cpu().numpy().tolist())
        if bi % 300 == 0:
            log(f'  E{epoch:02d}[{bi}/{len(train_dl)}] loss={np.mean(losses[-50:]):.4f}', t_start)

    scheduler.step()

    # Epoch 1 diagnostic — detect degenerate logits immediately
    if epoch == 1 and diag_logits:
        dl = np.array(diag_logits)
        log(f'  LOGIT CHECK: mean={dl.mean():.3f} std={dl.std():.3f} min={dl.min():.3f} max={dl.max():.3f}')
        if dl.std() < 0.05:
            log('  CRITICAL: Near-zero logit variance — model still collapsed.')
        else:
            log('  OK: Logit spread healthy — model is differentiating samples.')

    val_s,  val_l  = run_inference(model, val_dl)
    test_s, test_l = run_inference(model, test_dl)

    if len(val_s) == 0:
        log('ERROR: 0 val samples — aborting'); break

    val_auc  = float(roc_auc_score(val_l,  val_s))
    test_auc = float(roc_auc_score(test_l, test_s))
    val_eer  = compute_eer(val_s,  val_l)
    test_eer = compute_eer(test_s, test_l)
    lr_now   = optimizer.param_groups[0]['lr']
    gap      = abs(val_auc - test_auc)

    log(f'E{epoch:02d}/{MAX_EPOCHS} | Loss:{np.mean(losses):.4f} | LR:{lr_now:.2e} | '
        f'ValAUC:{val_auc:.4f} | TestAUC:{test_auc:.4f} | '
        f'ValEER:{val_eer:.2f}% | TestEER:{test_eer:.2f}% | '
        f'Gap:{gap:.4f} | ({time.time()-t_ep:.0f}s)')

    history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'lr': lr_now,
                    'val_auc': val_auc, 'test_auc': test_auc,
                    'val_eer': val_eer, 'test_eer': test_eer, 'auc_gap': gap})

    if val_auc > best_val_auc:
        best_val_auc = val_auc; best_epoch = epoch
        torch.save(model.state_dict(), '/kaggle/working/best_model_phase9.pt')
        log(f'  >> CHECKPOINT saved (ValAUC {val_auc:.4f})')

    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

log(f'Training done. Best: epoch={best_epoch} | ValAUC={best_val_auc:.4f}')
"""

# ─────────────────────────────────────────────────────────────────────────────
# CELL 6: Final evaluation
# ─────────────────────────────────────────────────────────────────────────────
CELL6 = """
import os as _os
if best_epoch != -1 and _os.path.exists('/kaggle/working/best_model_phase9.pt'):
    model.load_state_dict(torch.load('/kaggle/working/best_model_phase9.pt', map_location=DEVICE))
    model_note = f'best_model_phase9.pt (epoch {best_epoch})'
else:
    model_note = 'last epoch weights (no checkpoint improvement)'
log(f'Evaluating: {model_note}')

val_s,  val_l  = run_inference(model, val_dl)
test_s, test_l = run_inference(model, test_dl)

val_auc  = float(roc_auc_score(val_l,  val_s))
test_auc = float(roc_auc_score(test_l, test_s))
val_eer  = compute_eer(val_s,  val_l)
test_eer = compute_eer(test_s, test_l)
bins = np.linspace(0, 1, 11)
ece  = sum(abs(test_l[m].mean() - test_s[m].mean()) * m.mean()
           for i in range(10)
           if (m := ((test_s >= bins[i]) & (test_s < bins[i+1]))).sum() > 0)

log('')
log('='*70)
log('PHASE 9 FINAL RESULTS')
log('='*70)
log(f'  Phase 7 (old broken split):  EER 10.89% | AUC 0.9479')
log(f'  Phase 9 (all 19 attacks):    EER {test_eer:.2f}%  | AUC {test_auc:.4f} | ECE {ece:.4f}')
log(f'  Val  AUC: {val_auc:.4f}  | Val  EER: {val_eer:.2f}%')
log(f'  Test AUC: {test_auc:.4f}  | Test EER: {test_eer:.2f}%')
log(f'  Val/Test gap: {abs(val_auc-test_auc):.4f}  (was 0.02+ before split fix)')
log(f'  Target EER <= 8%: {"ACHIEVED" if test_eer <= 8.0 else f"Gap = {test_eer-8.0:.2f}pp"}')
log('='*70)

import pandas as pd
pd.DataFrame({'score': test_s.tolist(), 'label': test_l.tolist()}).to_csv(
    '/kaggle/working/phase9_test_scores.csv', index=False)
with open('/kaggle/working/phase9_results.json', 'w') as f:
    json.dump({
        'model_note':            model_note,
        'best_epoch':            best_epoch,
        'val_auc':               round(val_auc, 4),
        'test_auc':              round(test_auc, 4),
        'val_eer':               round(val_eer, 4),
        'test_eer':              round(test_eer, 4),
        'test_ece':              round(float(ece), 4),
        'pos_weight_used':       round(n_real/n_fake, 4),
        'n_fake_train':          n_fake,
        'n_real_train':          n_real,
        'phase7_baseline_eer':   10.89,
        'phase7_baseline_auc':   0.9479,
        'improvement_eer':       round(10.89 - test_eer, 4),
        'training_history':      history,
        'data_split':            'stratified_all19_attacks_70_15_15',
    }, f, indent=2)

log('Saved: phase9_results.json | best_model_phase9.pt | phase9_test_scores.csv')
"""

# ─────────────────────────────────────────────────────────────────────────────
# Assemble and write notebook
# ─────────────────────────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4, "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
    },
    "cells": [
        _md(
            "# Phase 9 Retrain v2 — Class-Balanced BCE, Fixed Forward Pass\n\n"
            "**Attach both datasets:**\n"
            "1. Phase 1 spectrograms (same as Phase 7)\n"
            "2. Phase 9 manifests (`Results/phase9outputs/` — train/val/test.json)\n\n"
            "**Enable GPU (T4). Runtime ~2.5 hours. Run all cells in order.**\n\n"
            "**Fixes in this version:**\n"
            "- All classes in one cell (no NameError)\n"
            "- `pos_weight = n_real/n_fake` to fix 88:12 class imbalance\n"
            "- Branch features computed once per forward pass (was 2x before)\n"
            "- SequentialLR (no scheduler conflict)\n"
            "- Robust DATA_ROOT detection with brute-force fallback"
        ),
        _code(CELL1),
        _code(CELL2),
        _code(CELL3),
        _code(CELL4),
        _code(CELL5),
        _code(CELL6),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "KAGGLE_PHASE9_RETRAIN_V2.ipynb"
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=2)
print(f"Notebook written: {out_path}")
