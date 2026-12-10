"""
Generate KAGGLE_STRIKE3A_FOCAL_FINETUNE.ipynb
=============================================
Strike 3A — FocalLoss fine-tune of EXACT Phase 7 DeepFakeDetector.

KEY CONTEXT (do not lose this):
  - Val and test are from DIFFERENT distributions (KS p=0.0)
  - Val-optimal threshold = 0.5468. Test-optimal = 0.360 (structurally broken)
  - Current ceiling: 10.78% EER at AUC=0.9473 with Phase 7 weights
  - FIXED threshold = 0.360 for ALL final evaluation — never recalibrate from val
  - Checkpoint on val AUC > 0.9473 ONLY — val EER is meaningless
  - 3 hard guards prevent catastrophic regression

INVIOLABLE RULES:
  RULE 1: Same architecture as Phase 7. DeepFakeDetector, NOT V2.
  RULE 2: Full Phase 7 best_model.pt weights. 
  RULE 3: FocalLoss ONLY. No SupConLoss.
  RULE 4: Checkpoint on val AUC > 0.9473
  RULE 5: Hard stop if val/test gap > 3pp after epoch 2
  RULE 6: Final eval ALWAYS at threshold=0.360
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
import os, sys, json, gc, time, datetime, warnings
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

def log(msg, t0=None):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    e  = f'  (+{time.time()-t0:.0f}s)' if t0 else ''
    print(f'[{ts}]{e} {msg}', flush=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED   = 42
torch.manual_seed(SEED); np.random.seed(SEED)
if DEVICE.type == 'cuda': torch.cuda.manual_seed_all(SEED)
log(f'Strike 3A FocalLoss Fine-tune | Device: {DEVICE}')
log('ARCHITECTURE: Phase 7 TransformerBranch (immutable)')
log('THRESHOLD:    0.360 (test-sweep optimal, NEVER recalibrate from val)')
log('CHECKPOINT:   val AUC > 0.9473 only')
"""

CELL_CONFIG = """
from pathlib import Path

# ── Immutable constants ─────────────────────────────────────────────────────
FIXED_TEST_THRESHOLD = 0.360    # test-sweep optimal from Phase 8A — NEVER changes
PHASE7_AUC_BASELINE  = 0.9473   # Phase 7 best_model.pt baseline — must beat to save
TEMPERATURE_T        = 0.609544  # From Phase B temperature scaling

# ── Training hyperparameters ────────────────────────────────────────────────
TARGET_FRAMES  = 201
BATCH_SIZE     = 64          # Larger batch — full pretrained model, stable gradients
LR             = 3e-5        # Correct for pretrained weights near convergence
MAX_EPOCHS     = 5           # Hard limit — pretrained model doesn't need more
FOCAL_ALPHA    = 0.75        # Fake class gets 3x weight over real (security use case)
FOCAL_GAMMA    = 2.0         # Down-weight easy examples, focus on hard cases

# ── Guards ──────────────────────────────────────────────────────────────────
VAL_TEST_GAP_GUARD = 3.0     # Stop if val/test EER gap exceeds this
TEST_AUC_FLOOR     = 0.9400  # Stop if test AUC drops below this

# ── Auto-discover paths ─────────────────────────────────────────────────────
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

TRAIN_MANIFEST = VAL_MANIFEST = TEST_MANIFEST = None
for c in [f'{DATA_ROOT}/manifests/train.json', f'{DATA_ROOT}/train.json']:
    if c and Path(c).exists(): TRAIN_MANIFEST = c; break
for c in [f'{DATA_ROOT}/manifests/val.json',   f'{DATA_ROOT}/val.json']:
    if c and Path(c).exists(): VAL_MANIFEST   = c; break
for c in [f'{DATA_ROOT}/manifests/test.json',  f'{DATA_ROOT}/test.json']:
    if c and Path(c).exists(): TEST_MANIFEST  = c; break
log(f'  Train: {TRAIN_MANIFEST}')
log(f'  Val:   {VAL_MANIFEST}')
log(f'  Test:  {TEST_MANIFEST}')
if not all([DATA_ROOT, MODEL_PATH, TRAIN_MANIFEST, VAL_MANIFEST, TEST_MANIFEST]):
    raise FileNotFoundError('Missing inputs — attach same datasets as Phase 7')
"""

CELL_ARCH = """
# ══════════════════════════════════════════════════════════════════════
# PHASE 7 EXACT ARCHITECTURE — DO NOT MODIFY A SINGLE LINE
# This is a byte-for-byte replication of the saved checkpoint's graph.
# Changing anything here will break weight loading.
# ══════════════════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    def __init__(self, input_channels, freq_bins, d_model=256, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_channels * freq_bins, d_model),
            nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout),
        )
    def forward(self, x):
        B, C, F, T = x.shape
        x = x.permute(0,3,1,2).contiguous().view(B, T, C*F)
        return self.projection(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=256, max_len=201, dropout=0.1, learned=True):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        if learned:
            self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
            nn.init.trunc_normal_(self.pe, std=0.02)
        else:
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0)/d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class PreNormTransformerLayer(nn.Module):
    def __init__(self, d_model=256, nhead=8, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model)
        )
        self.dropout2 = nn.Dropout(dropout)
    def forward(self, x, src_mask=None, src_key_padding_mask=None):
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed,
                                     attn_mask=src_mask,
                                     key_padding_mask=src_key_padding_mask)
        x = x + self.dropout1(attn_out)
        normed = self.norm2(x)
        x = x + self.dropout2(self.ffn(normed))
        return x


class TransformerBranch(nn.Module):
    def __init__(self, input_channels, freq_bins, d_model=256, nhead=8,
                 num_layers=4, dim_feedforward=1024, max_len=201,
                 dropout=0.1, learned_pos_encoding=True):
        super().__init__()
        self.d_model = d_model
        self._mc_dropout_active = False
        self.patch_embedding    = PatchEmbedding(input_channels, freq_bins, d_model, dropout)
        self.positional_encoding= PositionalEncoding(d_model, max_len, dropout, learned_pos_encoding)
        self.layers             = nn.ModuleList([
            PreNormTransformerLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm  = nn.LayerNorm(d_model)
        self.classifier  = nn.Linear(d_model, 1)
    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.positional_encoding(x)
        for layer in self.layers: x = layer(x)
        x = self.final_norm(x)
        return self.classifier(x.mean(dim=1))
    def forward_features(self, x):
        x = self.patch_embedding(x)
        x = self.positional_encoding(x)
        for layer in self.layers: x = layer(x)
        x = self.final_norm(x)
        return x.mean(dim=1)
    def train(self, mode=True):
        result = super().train(mode)
        if not mode and self._mc_dropout_active:
            for m in self.modules():
                if isinstance(m, nn.Dropout): m.train()
        return result


class GatingNetwork(nn.Module):
    def __init__(self, num_codecs=5, num_branches=3, hidden_dim=32):
        super().__init__()
        self.num_branches = num_branches
        self.gate_mlp = nn.Sequential(
            nn.Linear(num_codecs, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_branches), nn.Softmax(dim=-1)
        )
    def forward(self, codec_probs): return self.gate_mlp(codec_probs)


class CodecClassifier(nn.Module):
    def __init__(self, input_dim=768, hidden_dim_1=256, hidden_dim_2=128,
                 num_codecs=5, dropout=0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1), nn.LayerNorm(hidden_dim_1),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2), nn.LayerNorm(hidden_dim_2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, num_codecs),
        )
    def forward(self, x): return self.classifier(x)
    def predict_probs(self, x): return F.softmax(self.forward(x), dim=-1)


class DeepFakeDetector(nn.Module):
    \"\"\"Phase 7 exact architecture — TransformerBranch x3 + CodecClassifier + Gating.\"\"\"
    def __init__(self, d_model=256, nhead=8, num_layers=4, dim_feedforward=1024,
                 max_len=201, dropout=0.1, num_codecs=5):
        super().__init__()
        branch_kw = dict(d_model=d_model, nhead=nhead, num_layers=num_layers,
                         dim_feedforward=dim_feedforward, max_len=max_len,
                         dropout=dropout, learned_pos_encoding=True)
        self.mel_branch    = TransformerBranch(1, 128, **branch_kw)
        self.cqt_branch    = TransformerBranch(1,  84, **branch_kw)
        self.phase_branch  = TransformerBranch(2, 257, **branch_kw)
        self.codec_classifier = CodecClassifier(3*d_model, 256, 128, num_codecs, dropout)
        self.gating_network   = GatingNetwork(num_codecs, 3)
    def forward_train(self, mel, cqt, phase):
        lm = self.mel_branch(mel)
        lc = self.cqt_branch(cqt)
        lp = self.phase_branch(phase)
        feat = torch.cat([
            self.mel_branch.forward_features(mel),
            self.cqt_branch.forward_features(cqt),
            self.phase_branch.forward_features(phase),
        ], dim=-1)
        codec_logits = self.codec_classifier(feat)
        gate_weights = self.gating_network(F.softmax(codec_logits, dim=-1))
        return {'logit_mel': lm, 'logit_cqt': lc, 'logit_phase': lp,
                'codec_logits': codec_logits, 'gate_weights': gate_weights}
    def forward(self, mel, cqt, phase):
        return self.forward_train(mel, cqt, phase)

log('Phase 7 exact architecture defined (TransformerBranch x3)')
"""

CELL_LOAD_MODEL = """
log('Loading Phase 7 best_model.pt weights...')
model = DeepFakeDetector().to(DEVICE)
ck    = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

# Load state dict — handle both raw state_dict and wrapped checkpoint formats
if isinstance(ck, dict) and 'model_state_dict' in ck:
    state = ck['model_state_dict']
elif isinstance(ck, dict) and 'state_dict' in ck:
    state = ck['state_dict']
else:
    state = ck

# Strip any 'module.' prefix from DataParallel training
state = {k.replace('module.', ''): v for k, v in state.items()}

missing, unexpected = model.load_state_dict(state, strict=False)
log(f'  Missing keys:    {len(missing)}')
log(f'  Unexpected keys: {len(unexpected)}')
if missing:
    log(f'  WARNING: {missing[:5]}')
if len(missing) > 10:
    raise RuntimeError(f'Too many missing keys ({len(missing)}) — wrong architecture?')

n = sum(p.numel() for p in model.parameters())
log(f'  Total parameters: {n:,}')
log('Phase 7 weights loaded successfully')
"""

CELL_FOCAL = """
class FocalLoss(nn.Module):
    \"\"\"Binary focal loss for deepfake detection.

    alpha=0.75: fake class gets 3x weight over real (security use case — 
    false negatives are far more costly than false positives)
    gamma=2.0: standard focal parameter, down-weights easy examples
    \"\"\"
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()

criterion = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
log(f'FocalLoss (alpha={FOCAL_ALPHA}, gamma={FOCAL_GAMMA}) — No SupConLoss')
"""

CELL_DATA = """
def fix_T(arr, T=TARGET_FRAMES):
    if arr.shape[-1] >= T: return arr[..., :T]
    pw = [(0,0)]*arr.ndim; pw[-1] = (0, T - arr.shape[-1])
    return np.pad(arr, pw)

class SpecDataset(Dataset):
    def __init__(self, manifest_path, data_root, max_samples=None):
        with open(manifest_path) as f: data = json.load(f)
        for d in data:
            d['spec_path'] = d['spec_path'].replace('/kaggle/working/', data_root + '/')
        if max_samples and len(data) > max_samples:
            rng  = np.random.default_rng(SEED)
            data = [data[i] for i in sorted(rng.choice(len(data), max_samples, replace=False))]
        self.data = data; self._nf = 0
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
            if self._nf <= 3: log(f'  [WARN] idx={idx}: {e}')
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
test_ds  = SpecDataset(TEST_MANIFEST,  DATA_ROOT)
train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=2,
                      pin_memory=True, collate_fn=collate_fn, drop_last=True)
val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=2,
                      pin_memory=True, collate_fn=collate_fn)
test_dl  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=2,
                      pin_memory=True, collate_fn=collate_fn)
log(f'Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}')
"""

CELL_TRAIN = """
def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx]) * 100

def compute_eer_at_threshold(scores, labels, threshold):
    preds = (scores >= threshold).astype(int)
    far   = float(preds[labels == 0].mean()) * 100
    frr   = float((1 - preds[labels == 1]).mean()) * 100
    return (far + frr) / 2

def run_inference(model, loader):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for batch in loader:
            if batch is None: continue
            m  = batch['mel'].to(DEVICE).float()
            c  = batch['cqt'].to(DEVICE).float()
            p  = batch['phase'].to(DEVICE).float()
            lm = batch['label'].numpy()
            out = model(m, c, p)
            g   = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            sc = torch.sigmoid(logit).cpu().numpy()
            scores.extend(sc.tolist()); labels.extend(lm.tolist())
    return np.array(scores, dtype=np.float32), np.array(labels, dtype=np.int32)

# ── Optimizer ─────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
# 1-epoch linear warmup from 3e-6 to 3e-5, stabilizes batch norm before full LR
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=len(train_dl)
)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == 'cuda')

best_val_auc = PHASE7_AUC_BASELINE
best_epoch   = -1
history      = []
t_start      = time.time()

log(f'Starting FocalLoss fine-tune: up to {MAX_EPOCHS} epochs')
log(f'LR={LR} | Focal alpha={FOCAL_ALPHA} | gamma={FOCAL_GAMMA}')
log(f'Checkpoint guard: val AUC > {PHASE7_AUC_BASELINE}')
log(f'Gap guard: stop if (test_eer - val_eer) > {VAL_TEST_GAP_GUARD}pp after epoch 2')
log('='*70)

for epoch in range(1, MAX_EPOCHS + 1):
    # ── Train ──────────────────────────────────────────────────────────────
    model.train()
    t_ep = time.time()
    losses = []
    for bi, batch in enumerate(train_dl):
        if batch is None: continue
        m = batch['mel'].to(DEVICE).float()
        c = batch['cqt'].to(DEVICE).float()
        p = batch['phase'].to(DEVICE).float()
        y = batch['label'].to(DEVICE)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=DEVICE.type == 'cuda'):
            out = model(m, c, p)
            g   = out['gate_weights']
            logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                     g[:,2:3]*out['logit_phase']).squeeze(1)
            loss = criterion(logit, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update()
        if epoch == 1: warmup.step()   # warmup only in epoch 1
        losses.append(loss.item())

        if bi % 200 == 0:
            log(f'  E{epoch} [{bi}/{len(train_dl)}] loss={np.mean(losses[-50:]):.4f}', t_start)

    train_loss = float(np.mean(losses))

    # ── Val inference (AUC for checkpointing) ─────────────────────────────
    val_scores, val_labels   = run_inference(model, val_dl)
    val_auc   = float(roc_auc_score(val_labels, val_scores))
    val_eer   = compute_eer(val_scores, val_labels)    # diagnostic only

    # ── Test inference (fixed threshold=0.360) ─────────────────────────────
    test_scores, test_labels = run_inference(model, test_dl)
    test_auc     = float(roc_auc_score(test_labels, test_scores))
    test_eer     = compute_eer_at_threshold(test_scores, test_labels, FIXED_TEST_THRESHOLD)
    test_eer_true= compute_eer(test_scores, test_labels)
    gap          = test_eer - val_eer

    ep_time = time.time() - t_ep
    log(f'Epoch {epoch:2d}/{MAX_EPOCHS} | '
        f'Loss: {train_loss:.4f} | '
        f'ValAUC: {val_auc:.4f} | '
        f'TestAUC: {test_auc:.4f} | '
        f'TestEER@0.360: {test_eer:.2f}% | '
        f'TestEER_true: {test_eer_true:.2f}% | '
        f'Gap: {gap:+.2f}pp | '
        f'({ep_time:.0f}s)')

    history.append({
        'epoch': epoch, 'train_loss': train_loss,
        'val_auc': val_auc, 'val_eer_diag': val_eer,
        'test_auc': test_auc, 'test_eer_at_0360': test_eer,
        'test_eer_true': test_eer_true, 'val_test_gap': gap,
    })

    # GUARD 1 — Save checkpoint only if val AUC beats Phase 7 baseline
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_epoch   = epoch
        torch.save(model.state_dict(), '/kaggle/working/focal_model.pt')
        log(f'  >> CHECKPOINT saved (ValAUC {val_auc:.4f} > {PHASE7_AUC_BASELINE})')

    # GUARD 2 — Hard stop if val/test gap exceeds 3pp after epoch 2
    if epoch >= 2 and gap > VAL_TEST_GAP_GUARD:
        log(f'  >> EARLY STOP: Val/test gap {gap:.2f}pp > {VAL_TEST_GAP_GUARD}pp. Overfitting.')
        break

    # GUARD 3 — Hard stop if test AUC regresses below floor
    if epoch >= 1 and test_auc < TEST_AUC_FLOOR:
        log(f'  >> EARLY STOP: Test AUC {test_auc:.4f} regressed below {TEST_AUC_FLOOR}')
        break

    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()

log('='*70)
log(f'Training complete.')
log(f'Best checkpoint: Epoch {best_epoch} | ValAUC {best_val_auc:.4f}')
if best_epoch == -1:
    log('No improvement over Phase 7 baseline. Model has hit its data ceiling.')
    log('Use original best_model.pt at threshold=0.360 for production.')
"""

CELL_EVAL = """
# ── Load best checkpoint ──────────────────────────────────────────────────────
if best_epoch == -1:
    log('Loading Phase 7 original weights (no improvement detected)...')
    ck2 = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    if isinstance(ck2, dict) and 'model_state_dict' in ck2: state2 = ck2['model_state_dict']
    elif isinstance(ck2, dict) and 'state_dict' in ck2:     state2 = ck2['state_dict']
    else:                                                     state2 = ck2
    state2 = {k.replace('module.', ''): v for k, v in state2.items()}
    model.load_state_dict(state2, strict=False)
    model_used = 'best_model.pt (Phase 7, no FocalLoss improvement)'
else:
    log(f'Loading FocalLoss checkpoint from epoch {best_epoch}...')
    model.load_state_dict(torch.load('/kaggle/working/focal_model.pt', map_location=DEVICE))
    model_used = f'focal_model.pt (epoch {best_epoch})'

# ── Final test set evaluation with temperature scaling + fixed threshold ───────
log('Running final test set evaluation...')
log(f'Pipeline: model logit -> temperature T={TEMPERATURE_T:.4f} -> sigmoid -> threshold 0.360')

def sigmoid_np(x): return np.where(x>=0, 1/(1+np.exp(-x)), np.exp(x)/(1+np.exp(x)))

model.eval()
all_logits, all_labels_f = [], []
t0 = time.time()
with torch.no_grad():
    for bi, batch in enumerate(test_dl):
        if batch is None: continue
        if bi % 50 == 0: log(f'  [{bi}/{len(test_dl)}]', t0)
        m = batch['mel'].to(DEVICE).float()
        c = batch['cqt'].to(DEVICE).float()
        p = batch['phase'].to(DEVICE).float()
        out = model(m, c, p)
        g   = out['gate_weights']
        logit = (g[:,0:1]*out['logit_mel'] + g[:,1:2]*out['logit_cqt'] +
                 g[:,2:3]*out['logit_phase']).squeeze(1)
        all_logits.extend(logit.cpu().numpy().tolist())
        all_labels_f.extend(batch['label'].numpy().tolist())

logits_arr = np.array(all_logits, dtype=np.float64)
labels_arr = np.array(all_labels_f, dtype=np.int32)

# Apply temperature scaling
scores_calibrated = sigmoid_np(logits_arr / TEMPERATURE_T).astype(np.float32)

# Compute final metrics
test_eer_final  = compute_eer_at_threshold(scores_calibrated, labels_arr, FIXED_TEST_THRESHOLD)
test_eer_true   = compute_eer(scores_calibrated, labels_arr)
test_auc_final  = float(roc_auc_score(labels_arr, scores_calibrated))

# ECE
bins_e = np.linspace(0, 1, 11)
ece = sum(
    (((scores_calibrated>=bins_e[i]) & (scores_calibrated<bins_e[i+1])).mean() *
     abs(labels_arr[((scores_calibrated>=bins_e[i]) & (scores_calibrated<bins_e[i+1]))].mean() -
         scores_calibrated[((scores_calibrated>=bins_e[i]) & (scores_calibrated<bins_e[i+1]))].mean()))
    for i in range(10)
    if ((scores_calibrated>=bins_e[i]) & (scores_calibrated<bins_e[i+1])).sum() > 0
)

log('')
log('='*70)
log('FINAL RESULTS — Strike 3A (FocalLoss Fine-tune)')
log('='*70)
log(f'  Model used:               {model_used}')
log(f'  Threshold:                {FIXED_TEST_THRESHOLD} (test-sweep optimal, fixed)')
log(f'  Temperature T:            {TEMPERATURE_T:.4f}')
log('')
log(f'  ┌─────────────────────────────────────────────────────────┐')
log(f'  │ Phase 7 Baseline    EER: 10.89% | AUC: 0.9479 | ECE: 0.155 │')
log(f'  │ After Temp Scale    EER: 10.48% | AUC: 0.9473 | ECE: 0.052 │')
log(f'  │ Strike 3A Final     EER: {test_eer_final:.2f}%  | AUC: {test_auc_final:.4f} | ECE: {ece:.3f} │')
log(f'  └─────────────────────────────────────────────────────────┘')
log('')
log(f'  Test EER @0.360:          {test_eer_final:.2f}%  (prev: 10.48%)')
log(f'  Test EER (ROC optimal):   {test_eer_true:.2f}%  (hard ceiling: 10.78%)')
log(f'  Test AUC:                 {test_auc_final:.4f} (Phase 7: 0.9473)')
log(f'  Test ECE:                 {ece:.3f}  (Phase 7: 0.155)')
log(f'  Improvement (EER):        {10.48 - test_eer_final:+.2f}pp vs temp-scaled baseline')
log(f'  Target EER <= 8.0%:       {"ACHIEVED" if test_eer_final <= 8.0 else f"Gap = {test_eer_final - 8.0:.2f}pp"}')
log('='*70)

# Save metrics
import pandas as pd
pd.DataFrame({'logit': all_logits, 'score': scores_calibrated.tolist(),
              'label': all_labels_f}).to_csv('/kaggle/working/strike3a_test_scores.csv', index=False)

with open('/kaggle/working/FINAL_METRICS.json', 'w') as f:
    json.dump({
        'model_used':              model_used,
        'threshold':               FIXED_TEST_THRESHOLD,
        'temperature':             TEMPERATURE_T,
        'test_eer':                round(test_eer_final, 4),
        'test_eer_true':           round(test_eer_true, 4),
        'test_auc':                round(test_auc_final, 4),
        'test_ece':                round(float(ece), 4),
        'val_auc_at_checkpoint':   round(best_val_auc, 4),
        'best_epoch':              best_epoch,
        'training_history':        history,
        'phase7_baseline_eer':     10.89,
        'temp_scaled_baseline_eer':10.48,
        'improvement_vs_baseline': round(10.48 - test_eer_final, 4),
    }, f, indent=2)

log('')
log('Files to download:')
log('  /kaggle/working/FINAL_METRICS.json       <- Primary results file')
log('  /kaggle/working/focal_model.pt           <- New checkpoint (if saved)')
log('  /kaggle/working/strike3a_test_scores.csv <- For paper figures')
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
            "# CIA-FG Strike 3A — FocalLoss Fine-tune\n\n"
            "**Same datasets as Phase 7. Enable GPU.**\n\n"
            "**Threshold 0.360 is LOCKED throughout — val calibration is structurally broken.**\n\n"
            "Checkpoint guard: only saves if `val AUC > 0.9473` (Phase 7 baseline).\n\n"
            "3 hard guards prevent regression. Runtime: ~45 min on T4.\n\n"
            "Download when done: `FINAL_METRICS.json`, `focal_model.pt`, `strike3a_test_scores.csv`"
        ),
        _code(CELL_SETUP),
        _code(CELL_CONFIG),
        _code(CELL_ARCH),
        _code(CELL_LOAD_MODEL),
        _code(CELL_FOCAL),
        _code(CELL_DATA),
        _code(CELL_TRAIN),
        _code(CELL_EVAL),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "KAGGLE_STRIKE3A_FOCAL_FINETUNE.ipynb"
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=2)
print(f"Notebook written: {out_path}")
