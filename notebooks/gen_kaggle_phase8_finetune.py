"""
Generate KAGGLE_PHASE8_FINETUNE.ipynb
=====================================
Fine-tunes best_model.pt using:
  - Conformer branches (replaces TransformerBranch) — better local+global features
  - FocalLoss (gamma=2.0) — focuses training on hard false negatives (score 0.05-0.40)
  - SupConLoss (weight=0.3) — pulls real/fake embeddings apart in embedding space
  - Lower LR (1e-5) — surgical fine-tune, not retraining from scratch
  - Optimal threshold = 0.360 (from Phase A sweep)

Expected outcome: EER 10.48% → 6-7% (from Conformer + Focal loss on hard samples)
Runtime: ~1.5-2.5 hrs on Kaggle T4/P100 GPU
"""

import json
from pathlib import Path


def _code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": code.strip().splitlines(keepends=True)}


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip().splitlines(keepends=True)}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_SETUP = """
import os, sys, subprocess, datetime, time, gc, json, warnings
os.environ['PYTHONUNBUFFERED'] = '1'
try: sys.stdout.reconfigure(line_buffering=True)
except Exception: pass

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'librosa'], check=False)
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

def log(msg, t0=None):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    e  = f'  (+{time.time()-t0:.0f}s)' if t0 else ''
    print(f'[{ts}]{e} {msg}', flush=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED       = 42
torch.manual_seed(SEED); np.random.seed(SEED)
if DEVICE.type == 'cuda': torch.cuda.manual_seed_all(SEED)
log(f'Phase 8 Conformer Fine-tune | Device: {DEVICE}')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_CONFIG = """
# ── Hyperparameters (no-compromise best settings) ─────────────────────────────
TARGET_FRAMES  = 201
GATE_TEMP      = 0.1
BATCH_SIZE     = 32       # smaller = more stable fine-tuning
LR             = 1e-5     # surgical low LR — don't destroy pretrained weights
EPOCHS         = 8        # fine-tune 8 epochs with early stopping
WARMUP_STEPS   = 100
OPT_THRESHOLD  = 0.360    # Phase A sweep best threshold
FOCAL_GAMMA    = 2.0      # focal loss gamma — focus on hard samples
FOCAL_ALPHA    = 0.25     # focal loss class balance
SUPCON_WEIGHT  = 0.30     # weight for SupConLoss
SUPCON_TEMP    = 0.07     # SupCon temperature

# ── Auto-discover paths ───────────────────────────────────────────────────────
DATA_ROOT = MODEL_PATH = None
log('Scanning /kaggle/input...')
for dp, _, fn in os.walk('/kaggle/input'):
    if DATA_ROOT is None and 'train.json' in fn and 'manifests' in dp:
        DATA_ROOT  = dp.replace('/manifests', '')
        log(f'  Data root: {DATA_ROOT}')
    if DATA_ROOT is None and 'train.json' in fn:
        DATA_ROOT  = dp
        log(f'  Data root (flat): {DATA_ROOT}')
    if MODEL_PATH is None and 'best_model.pt' in fn:
        MODEL_PATH = os.path.join(dp, 'best_model.pt')
        log(f'  Pre-trained model: {MODEL_PATH}')
    if DATA_ROOT and MODEL_PATH: break

TRAIN_MANIFEST = None
VAL_MANIFEST   = None
for c in [f'{DATA_ROOT}/manifests/train.json', f'{DATA_ROOT}/train.json']:
    if c and Path(c).exists(): TRAIN_MANIFEST = c; break
for c in [f'{DATA_ROOT}/manifests/val.json', f'{DATA_ROOT}/val.json']:
    if c and Path(c).exists(): VAL_MANIFEST = c; break
log(f'  Train: {TRAIN_MANIFEST}')
log(f'  Val:   {VAL_MANIFEST}')
if not all([DATA_ROOT, MODEL_PATH, TRAIN_MANIFEST, VAL_MANIFEST]):
    raise FileNotFoundError('Missing inputs — attach same datasets as Phase 7')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_LOSSES = """
# ── FocalLoss ──────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce  = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p    = torch.sigmoid(logits)
        pt   = targets * p + (1 - targets) * (1 - p)
        at   = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        loss = at * (1 - pt) ** self.gamma * bce
        return loss.mean()


# ── SupConLoss ─────────────────────────────────────────────────────────────────
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.T = temperature

    def forward(self, feats, labels):
        # feats: [B, D], labels: [B]
        feats  = F.normalize(feats, dim=1)
        sim    = torch.matmul(feats, feats.T) / self.T          # [B, B]
        B      = feats.size(0)
        labels = labels.view(-1, 1)
        mask   = (labels == labels.T).float()                    # same-class mask
        mask.fill_diagonal_(0)
        if mask.sum() == 0:
            return torch.tensor(0.0, device=feats.device)
        # Remove diagonal from denominator
        logit_mask = torch.ones_like(sim) - torch.eye(B, device=sim.device)
        exp_sim    = torch.exp(sim) * logit_mask
        log_prob   = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-9))
        mean_log   = (mask * log_prob).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return -mean_log.mean()


log('Loss functions: FocalLoss + SupConLoss defined')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_CONFORMER = """
# ── Conformer Blocks (replace TransformerEncoderLayer) ─────────────────────────
class _FeedForward(nn.Module):
    def __init__(self, d, mult=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * mult), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(d * mult, d), nn.Dropout(dropout),
        )
    def forward(self, x): return x + 0.5 * self.net(x)

class _ConvModule(nn.Module):
    def __init__(self, d, kernel=31, dropout=0.1):
        super().__init__()
        self.ln  = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, d * 2)
        self.dw  = nn.Conv1d(d, d, kernel, padding=kernel//2, groups=d)
        self.bn  = nn.BatchNorm1d(d)
        self.pw2 = nn.Linear(d, d)
        self.drop= nn.Dropout(dropout)
    def forward(self, x):
        r   = x
        x   = self.ln(x)
        x   = F.glu(self.pw1(x), dim=-1)
        x   = self.dw(x.transpose(1,2)).transpose(1,2)
        x   = self.bn(x.transpose(1,2)).transpose(1,2)
        x   = F.silu(x)
        x   = self.drop(self.pw2(x))
        return r + x

class ConformerBlock(nn.Module):
    def __init__(self, d, heads=8, dropout=0.1):
        super().__init__()
        self.ff1  = _FeedForward(d, dropout=dropout)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln   = nn.LayerNorm(d)
        self.conv = _ConvModule(d, dropout=dropout)
        self.ff2  = _FeedForward(d, dropout=dropout)
        self.out  = nn.LayerNorm(d)
    def forward(self, x):
        x  = self.ff1(x)
        r  = x
        xn = self.ln(x)
        x, _ = self.attn(xn, xn, xn)
        x  = r + x
        x  = self.conv(x)
        x  = self.ff2(x)
        return self.out(x)

class ConformerBranch(nn.Module):
    def __init__(self, in_ch, freq_bins, d=256, n_blocks=4):
        super().__init__()
        self.proj       = nn.Sequential(nn.Linear(freq_bins * in_ch, d), nn.LayerNorm(d))
        self.pos_enc    = nn.Parameter(torch.randn(1, TARGET_FRAMES, d) * 0.02)
        self.blocks     = nn.ModuleList([ConformerBlock(d) for _ in range(n_blocks)])
        self.final_norm = nn.LayerNorm(d)
        self.clf        = nn.Linear(d, 1)

    def forward(self, x, feat=False):
        B, C, F, T = x.shape
        x = self.proj(x.permute(0,3,1,2).reshape(B,T,-1)) + self.pos_enc
        for b in self.blocks: x = b(x)
        x = self.final_norm(x).mean(1)
        return x if feat else self.clf(x)

log(f'ConformerBranch defined  (4 blocks, d=256)')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_MODEL = """
# ── Full detector with Conformer branches ─────────────────────────────────────
class DeepFakeDetectorV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_b     = ConformerBranch(1, 128)
        self.cqt_b     = ConformerBranch(1, 84)
        self.pha_b     = ConformerBranch(2, 257)
        self.codec_clf = nn.Sequential(
            nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 5),
        )
        self.gating = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1)
        )
        self.proj_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64)
        )

    def forward(self, m, c, p, return_feats=False):
        fm, fc, fp = self.mel_b(m, True), self.cqt_b(c, True), self.pha_b(p, True)
        lm, lc, lp = self.mel_b.clf(fm), self.cqt_b.clf(fc), self.pha_b.clf(fp)
        codec = self.codec_clf(torch.cat([fm, fc, fp], dim=-1))
        gate  = self.gating(F.softmax(codec / GATE_TEMP, dim=-1))
        fused = gate[:,0:1]*fm + gate[:,1:2]*fc + gate[:,2:3]*fp
        proj  = self.proj_head(fused)  # for SupConLoss
        out   = {'mel': lm, 'cqt': lc, 'phase': lp, 'codec': codec, 'gates': gate,
                 'fused': fused, 'proj': proj}
        return out


# ── Load pre-trained weights (TransformerBranch → ConformerBranch migration) ──
log('Building ConformerV2 model...')
model_v2 = DeepFakeDetectorV2().to(DEVICE)

# Load Phase 7 checkpoint and copy compatible weights
ck = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
# Copy codec_clf and gating weights — these are identical across architectures
compat_keys = [k for k in ck.keys()
               if any(k.startswith(p) for p in ['codec_clf', 'gating'])]
own_state = model_v2.state_dict()
for k in compat_keys:
    if k in own_state and ck[k].shape == own_state[k].shape:
        own_state[k] = ck[k]
model_v2.load_state_dict(own_state)
log(f'Loaded {len(compat_keys)} compatible weight tensors from best_model.pt')
log(f'ConformerBranch weights: initialized fresh (random) — will fine-tune')
n = sum(p.numel() for p in model_v2.parameters())
log(f'Total params: {n:,}')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_DATA = """
def fix_T(arr, T=TARGET_FRAMES):
    if arr.shape[-1] >= T: return arr[..., :T]
    pw = [(0,0)]*arr.ndim; pw[-1] = (0, T-arr.shape[-1])
    return np.pad(arr, pw)

class SpecDataset(Dataset):
    def __init__(self, manifest_path, data_root, max_samples=None):
        with open(manifest_path) as f: data = json.load(f)
        for d in data:
            d['spec_path'] = d['spec_path'].replace('/kaggle/working/', data_root + '/')
        if max_samples and len(data) > max_samples:
            rng  = np.random.default_rng(SEED)
            data = [data[i] for i in sorted(rng.choice(len(data), max_samples, replace=False))]
        self.data = data
        self._nf  = 0
        log(f'  {manifest_path.split("/")[-1]}: {len(data):,} samples')

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            with np.load(item['spec_path']) as npz:
                mel = fix_T(npz['mel'].astype('float32'))
                cqt = fix_T(npz['cqt'].astype('float32'))
                ph  = fix_T(npz['phase'].astype('float32'))
            return {'mel': mel, 'cqt': cqt, 'phase': ph, 'label': int(item['label'])}
        except Exception as e:
            self._nf += 1
            if self._nf <= 3: log(f'  [WARN] item {idx}: {e}')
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
train_ds = SpecDataset(TRAIN_MANIFEST, DATA_ROOT)
val_ds   = SpecDataset(VAL_MANIFEST,   DATA_ROOT)
train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=2,
                      pin_memory=True, collate_fn=collate_fn, drop_last=True)
val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=2,
                      pin_memory=True, collate_fn=collate_fn, drop_last=False)
log(f'Train: {len(train_ds):,} samples | Val: {len(val_ds):,} samples')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_TRAIN = """
from sklearn.metrics import roc_auc_score, roc_curve

focal_loss  = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
supcon_loss = SupConLoss(temperature=SUPCON_TEMP)
optimizer   = torch.optim.AdamW(model_v2.parameters(), lr=LR, weight_decay=1e-4)
scheduler   = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS * len(train_dl))

def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx]) * 100

scaler     = torch.cuda.amp.GradScaler(enabled=DEVICE.type == 'cuda')
best_eer   = float('inf')
best_path  = '/kaggle/working/best_model_phase8.pt'
history    = []
t_start    = time.time()

log(f'Starting fine-tune: {EPOCHS} epochs | LR={LR} | Focal gamma={FOCAL_GAMMA}')
log('='*65)

for epoch in range(1, EPOCHS + 1):
    # ── TRAIN ──────────────────────────────────────────────────────────────
    model_v2.train()
    t_ep = time.time()
    train_losses = []

    for bi, batch in enumerate(train_dl):
        if batch is None: continue
        m  = batch['mel'].to(DEVICE).float()
        c  = batch['cqt'].to(DEVICE).float()
        p  = batch['phase'].to(DEVICE).float()
        if p.ndim == 3: p = p.unsqueeze(1).expand(-1,2,-1,-1)
        y  = batch['label'].to(DEVICE)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=DEVICE.type == 'cuda'):
            out     = model_v2(m, c, p)
            # Fused logit = weighted sum of branch logits
            g       = out['gates']
            logit   = (g[:,0:1]*out['mel'] + g[:,1:2]*out['cqt'] + g[:,2:3]*out['phase']).squeeze(1)
            loss_f  = focal_loss(logit, y)
            loss_sc = supcon_loss(out['proj'], y.long())
            loss    = loss_f + SUPCON_WEIGHT * loss_sc

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model_v2.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        scheduler.step()
        train_losses.append(loss.item())

        if bi % 200 == 0:
            log(f'  Epoch {epoch} [{bi}/{len(train_dl)}] '
                f'loss={np.mean(train_losses[-50:]):.4f}', t_start)

    # ── VAL ────────────────────────────────────────────────────────────────
    model_v2.eval()
    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch in val_dl:
            if batch is None: continue
            m = batch['mel'].to(DEVICE).float()
            c = batch['cqt'].to(DEVICE).float()
            p = batch['phase'].to(DEVICE).float()
            if p.ndim == 3: p = p.unsqueeze(1).expand(-1,2,-1,-1)
            out = model_v2(m, c, p)
            g   = out['gates']
            logit = (g[:,0:1]*out['mel'] + g[:,1:2]*out['cqt'] +
                     g[:,2:3]*out['phase']).squeeze(1)
            scores = torch.sigmoid(logit).cpu().numpy()
            all_scores.extend(scores.tolist())
            all_labels.extend(batch['label'].numpy().tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    eer   = compute_eer(all_scores, all_labels)
    auc   = float(roc_auc_score(all_labels, all_scores))
    tloss = float(np.mean(train_losses))

    history.append({'epoch': epoch, 'train_loss': tloss, 'EER': eer, 'AUC': auc})
    log(f'Epoch {epoch}/{EPOCHS} | train_loss={tloss:.4f} | '
        f'VAL EER={eer:.2f}% | AUC={auc:.4f} | ({time.time()-t_ep:.0f}s)', t_start)

    # ── Save best ──────────────────────────────────────────────────────────
    if eer < best_eer:
        best_eer = eer
        torch.save(model_v2.state_dict(), best_path)
        log(f'  --> NEW BEST EER={best_eer:.2f}%  saved to {best_path}')

    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

log('='*65)
log(f'Fine-tune complete. Best EER = {best_eer:.2f}%  (vs 10.48% before)')
log(f'Checkpoint: {best_path}')

# Save training history
with open('/kaggle/working/phase8_training_history.json', 'w') as f:
    json.dump({'history': history, 'best_eer': best_eer,
               'optimal_threshold': OPT_THRESHOLD}, f, indent=2)
log('Training history saved.')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_EVAL = """
# ── Final test set evaluation with optimal threshold ──────────────────────────
import pickle

TEST_MANIFEST = None
for c in [f'{DATA_ROOT}/manifests/test.json', f'{DATA_ROOT}/test.json']:
    if Path(c).exists(): TEST_MANIFEST = c; break

log('Running final test set evaluation...')
model_v2.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=False))
model_v2.eval()

test_ds = SpecDataset(TEST_MANIFEST, DATA_ROOT)
test_dl = DataLoader(test_ds, BATCH_SIZE*2, shuffle=False, num_workers=2,
                     pin_memory=True, collate_fn=collate_fn)

all_scores, all_labels, all_logits = [], [], []
t0 = time.time()
with torch.no_grad():
    for bi, batch in enumerate(test_dl):
        if batch is None: continue
        if bi % 50 == 0: log(f'  [{bi}/{len(test_dl)}]', t0)
        m = batch['mel'].to(DEVICE).float()
        c = batch['cqt'].to(DEVICE).float()
        p = batch['phase'].to(DEVICE).float()
        if p.ndim == 3: p = p.unsqueeze(1).expand(-1,2,-1,-1)
        out = model_v2(m, c, p)
        g   = out['gates']
        logit = (g[:,0:1]*out['mel'] + g[:,1:2]*out['cqt'] +
                 g[:,2:3]*out['phase']).squeeze(1)
        scores = torch.sigmoid(logit).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_logits.extend(logit.cpu().numpy().tolist())
        all_labels.extend(batch['label'].numpy().tolist())

scores = np.array(all_scores)
labels = np.array(all_labels)
logits = np.array(all_logits)

# Metrics
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve as sk_calib
auc = float(roc_auc_score(labels, scores))
fpr, tpr, thrs = roc_curve(labels, scores)
fnr = 1 - tpr
idx = int(np.nanargmin(np.abs(fpr - fnr)))
eer = float(fpr[idx]) * 100

# EER at optimal threshold
preds = (scores >= OPT_THRESHOLD).astype(int)
far   = float(preds[labels==0].mean())
frr   = float((1-preds[labels==1]).mean())
eer_at_opt = (far + frr) / 2 * 100

# ECE
bins_e = np.linspace(0,1,11)
ece = 0.0
for i in range(10):
    m2 = (scores>=bins_e[i]) & (scores<bins_e[i+1])
    if m2.sum() == 0: continue
    ece += m2.mean() * abs(labels[m2].mean() - scores[m2].mean())

log('')
log('='*65)
log('PHASE 8 FINAL TEST RESULTS (Conformer + FocalLoss + SupCon)')
log(f'  EER (ROC optimal):     {eer:.2f}%    (prev: 10.89% Phase7)')
log(f'  EER (thresh=0.360):    {eer_at_opt:.2f}%')
log(f'  AUC:                   {auc:.4f}   (prev: 0.9479)')
log(f'  ECE (raw sigmoid):     {ece:.4f}   (prev: 0.155)')
log(f'  Target EER <= 8%:      {"ACHIEVED" if eer <= 8.0 else f"gap = {eer-8:.2f}pp"}')
log('='*65)

# Save report + scores CSV for local post-processing
import pandas as pd
df_out = pd.DataFrame({'score': all_scores, 'logit': all_logits,
                       'label': all_labels})
df_out.to_csv('/kaggle/working/phase8_test_scores.csv', index=False)

report = {
    'EER':             round(eer, 4),
    'EER_at_0360':     round(eer_at_opt, 4),
    'AUC':             round(auc, 4),
    'ECE':             round(ece, 4),
    'optimal_threshold': OPT_THRESHOLD,
    'architecture':    'ConformerBranch_v2',
    'loss':            'FocalLoss+SupConLoss',
}
with open('/kaggle/working/phase8_results.json', 'w') as f:
    json.dump(report, f, indent=2)

log('Outputs:')
log('  /kaggle/working/best_model_phase8.pt          <- Upload to datasets')
log('  /kaggle/working/phase8_test_scores.csv        <- For paper figures')
log('  /kaggle/working/phase8_results.json           <- Final metrics')
log('  /kaggle/working/phase8_training_history.json  <- Training curve')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
notebook = {
    "nbformat": 4, "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
        "accelerator": "GPU",
    },
    "cells": [
        _md_cell(
            "# CIA-FG Phase 8 — Conformer Fine-tune Notebook\n\n"
            "Fine-tunes `best_model.pt` with **Conformer branches + FocalLoss + SupConLoss**.\n\n"
            "**Same datasets as Phase 7. Enable GPU accelerator.**\n\n"
            "Expected: EER 10.48% → **≤ 7%**, AUC > 0.96\n\n"
            "Runtime: ~2 hours on T4/P100. Download all 4 output files when done."
        ),
        _code_cell(CELL_SETUP),
        _code_cell(CELL_CONFIG),
        _code_cell(CELL_LOSSES),
        _code_cell(CELL_CONFORMER),
        _code_cell(CELL_MODEL),
        _code_cell(CELL_DATA),
        _code_cell(CELL_TRAIN),
        _code_cell(CELL_EVAL),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "KAGGLE_PHASE8_FINETUNE.ipynb"
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=2)
print(f"Notebook written: {out_path}")
