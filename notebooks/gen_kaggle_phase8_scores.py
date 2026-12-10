"""
Generate kaggle_phase8_score_extraction.ipynb
=============================================
Uses the SAME auto-discovery pattern as Phase 7 notebook (os.walk over /kaggle/input).
No manual path updates needed — just attach the same datasets as Phase 7 and run.

Run locally:
    python notebooks/gen_kaggle_phase8_scores.py

This writes: notebooks/kaggle_phase8_score_extraction.ipynb
Upload to Kaggle with the same datasets as Phase 7, run, download the CSVs.
"""

import json
from pathlib import Path


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.strip().splitlines(keepends=True),
    }


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_SETUP = """
import os, sys, subprocess
os.environ['PYTHONUNBUFFERED'] = '1'
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'librosa', 'scikit-learn'], check=False)

import json, pickle, time, gc, datetime, warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import roc_auc_score, roc_curve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings('ignore')

def log(msg):
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    print(f'[{ts}] {msg}', flush=True)

DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CODEC_MAP  = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}
BATCH_SIZE = 128

log(f'PHASE 8 — Score Extraction Notebook')
log(f'Device: {DEVICE}  |  PyTorch: {torch.__version__}')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_DISCOVER = """
# ── Auto-discover all required files (same pattern as Phase 7) ─────────────────
DATA_ROOT   = None
MODEL_PATH  = None
ORACLE_PATH = None
THRESH_PATH = None

log('Scanning /kaggle/input ...')
for dirpath, _, filenames in os.walk('/kaggle/input'):
    if DATA_ROOT is None and 'test.json' in filenames and 'manifests' in dirpath:
        DATA_ROOT  = dirpath.replace('/manifests', '')
        log(f'  Data root        : {DATA_ROOT}')
    if DATA_ROOT is None and 'test.json' in filenames:
        DATA_ROOT  = dirpath
        log(f'  Data root (flat) : {DATA_ROOT}')
    if MODEL_PATH is None and 'best_model.pt' in filenames:
        MODEL_PATH = os.path.join(dirpath, 'best_model.pt')
        log(f'  Model            : {MODEL_PATH}')
    if ORACLE_PATH is None and 'codec_oracle.pkl' in filenames:
        ORACLE_PATH = os.path.join(dirpath, 'codec_oracle.pkl')
        log(f'  Codec oracle     : {ORACLE_PATH}')
    if THRESH_PATH is None and 'codec_thresholds.json' in filenames:
        THRESH_PATH = os.path.join(dirpath, 'codec_thresholds.json')
        log(f'  Thresholds       : {THRESH_PATH}')

# Find manifests with flexible path
TEST_MANIFEST = None
VAL_MANIFEST  = None
for candidate in [
    f'{DATA_ROOT}/manifests/test.json',
    f'{DATA_ROOT}/test.json',
]:
    if candidate and Path(candidate).exists():
        TEST_MANIFEST = candidate
        break

for candidate in [
    f'{DATA_ROOT}/manifests/val.json',
    f'{DATA_ROOT}/val.json',
]:
    if candidate and Path(candidate).exists():
        VAL_MANIFEST = candidate
        break

log(f'  Test manifest    : {TEST_MANIFEST}')
log(f'  Val manifest     : {VAL_MANIFEST}')

if not all([DATA_ROOT, MODEL_PATH, TEST_MANIFEST]):
    log('ERROR: Could not find required files. Listing all discovered files:')
    for dp, _, fn in os.walk('/kaggle/input'):
        if fn:
            log(f'  {dp}: {fn[:8]}')
    raise FileNotFoundError(
        'Missing inputs. Attach the same datasets as in Phase 7 notebook:\\n'
        '  - deepfake-phase1 (spectrograms + manifests)\\n'
        '  - Phase 2 output (best_model.pt)\\n'
        '  - Phase 5 output (codec_oracle.pkl, codec_thresholds.json)'
    )

log('All required files found. Proceeding...')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_MODEL = """
# ── Model definition (identical to Phase 7 / Phase 8 architecture) ─────────────
TARGET_FRAMES = 201
GATE_TEMP     = 0.1

class TransformerBranch(nn.Module):
    def __init__(self, in_ch, freq_bins, d=256):
        super().__init__()
        self.proj       = nn.Sequential(nn.Linear(freq_bins * in_ch, d), nn.LayerNorm(d))
        self.pos_enc    = nn.Parameter(torch.randn(1, TARGET_FRAMES, d) * 0.02)
        self.layers     = nn.ModuleList([
            nn.TransformerEncoderLayer(d, 8, d*4, 0.1, batch_first=True, activation='gelu')
            for _ in range(4)
        ])
        self.final_norm = nn.LayerNorm(d)
        self.clf        = nn.Linear(d, 1)

    def forward(self, x, feat=False):
        B, C, F, T = x.shape
        x = self.proj(x.permute(0, 3, 1, 2).reshape(B, T, -1)) + self.pos_enc
        for l in self.layers:
            x = l(x)
        x = self.final_norm(x).mean(1)
        return x if feat else self.clf(x)


class DeepFakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_b     = TransformerBranch(1, 128)
        self.cqt_b     = TransformerBranch(1, 84)
        self.pha_b     = TransformerBranch(2, 257)
        self.codec_clf = nn.Sequential(
            nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(128, 5),
        )
        self.gating = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1)
        )

    def forward(self, m, c, p):
        fm, fc, fp = self.mel_b(m, True), self.cqt_b(c, True), self.pha_b(p, True)
        lm, lc, lp = self.mel_b.clf(fm), self.cqt_b.clf(fc), self.pha_b.clf(fp)
        codec = self.codec_clf(torch.cat([fm, fc, fp], dim=-1))
        gate  = self.gating(F.softmax(codec / GATE_TEMP, dim=-1))
        return {'mel': lm, 'cqt': lc, 'phase': lp, 'codec': codec, 'gates': gate}


t0 = time.time()
log('Loading best_model.pt...')
detector = DeepFakeDetector().to(DEVICE)
detector.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))
detector.eval()
n_params = sum(p.numel() for p in detector.parameters())
log(f'Detector loaded: {n_params:,} params  ({time.time()-t0:.1f}s)')

# ── Oracle ─────────────────────────────────────────────────────────────────────
oracle_clf    = None
oracle_scaler = None
oracle_name   = 'none'
if ORACLE_PATH:
    with open(ORACLE_PATH, 'rb') as f:
        bundle = pickle.load(f)
    oracle_clf    = bundle['model']
    oracle_scaler = bundle['scaler']
    oracle_name   = bundle.get('name', 'sklearn')
    log(f'Oracle loaded: {oracle_name}')
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_DATASET = """
def fix_T(arr, T=TARGET_FRAMES):
    if arr.shape[-1] >= T:
        return arr[..., :T]
    pw = [(0, 0)] * arr.ndim
    pw[-1] = (0, T - arr.shape[-1])
    return np.pad(arr, pw)


def extract_oracle_features(mel):
    mel2d = mel[0] if mel.ndim == 3 else mel
    flat  = mel2d.ravel()
    return np.concatenate([
        mel2d.mean(axis=1), mel2d.std(axis=1),
        np.array([float(flat.mean()), float(flat.std()),
                  float(skew(flat)),  float(kurtosis(flat)),
                  float(np.percentile(flat, 10)),
                  float(np.percentile(flat, 90))], dtype='float32')
    ])


class SpecDataset(Dataset):
    def __init__(self, manifest_path, max_samples=None):
        with open(manifest_path) as f:
            data = json.load(f)

        # ── Fix spec_path: manifests saved during Phase 1 on Kaggle point to
        # /kaggle/working/... but on a new kernel the dataset is mounted under
        # /kaggle/input/...  Same fix as Phase 7 FinalTestDataset.
        for d in data:
            d['spec_path'] = d['spec_path'].replace('/kaggle/working/', DATA_ROOT + '/')

        if max_samples and len(data) > max_samples:
            rng  = np.random.default_rng(42)
            idxs = rng.choice(len(data), max_samples, replace=False)
            data = [data[i] for i in sorted(idxs)]

        self.data = data
        self._n_failed = 0   # track failures for logging
        log(f'  Dataset: {len(self.data):,} samples | '
            f'codecs={dict(Counter(d["codec_label"] for d in self.data))}')
        # Quick sanity-check: verify first file actually exists
        first_path = data[0]['spec_path'] if data else 'N/A'
        log(f'  Sample spec_path check: {first_path} → exists={Path(first_path).exists()}')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            with np.load(item['spec_path']) as npz:
                mel = fix_T(npz['mel'].astype('float32'))
                cqt = fix_T(npz['cqt'].astype('float32'))
                ph  = fix_T(npz['phase'].astype('float32'))
            if not (np.isfinite(mel).all() and np.isfinite(cqt).all()):
                return None
            return {
                'mel':       mel,
                'cqt':       cqt,
                'phase':     ph,
                'oracle_ft': extract_oracle_features(mel),
                'label':     int(item['label']),
                'codec':     CODEC_MAP.get(int(item['codec_label']), 'Unknown'),
            }
        except Exception as e:
            self._n_failed += 1
            if self._n_failed <= 3:   # surface first few errors
                log(f'  [WARN] Item {idx} failed: {e} | path={item["spec_path"][:80]}')
            return None


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {
        'mel':       torch.tensor(np.stack([b['mel']   for b in batch])),
        'cqt':       torch.tensor(np.stack([b['cqt']   for b in batch])),
        'phase':     torch.tensor(np.stack([b['phase'] for b in batch])),
        'oracle_ft': torch.tensor(np.stack([b['oracle_ft'] for b in batch])),
        'label':     [b['label']  for b in batch],
        'codec':     [b['codec']  for b in batch],
    }
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_INFER = """
@torch.no_grad()
def run_inference(manifest_path, split_name, max_samples=None):
    log(f'Running inference on {split_name} split...')
    ds = SpecDataset(manifest_path, max_samples=max_samples)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=2,
                    pin_memory=True, collate_fn=collate_fn, drop_last=False)

    records = []
    t0 = time.time()

    for bi, batch in enumerate(dl):
        if batch is None:
            continue
        if bi % 20 == 0:
            log(f'  [{bi}/{len(dl)}] {len(records)} samples so far...')

        m  = batch['mel'].to(DEVICE).float()
        c  = batch['cqt'].to(DEVICE).float()
        p  = batch['phase'].to(DEVICE).float()
        if p.ndim == 3:
            p = p.unsqueeze(1).expand(-1, 2, -1, -1)

        out    = detector(m, c, p)
        gates  = out['gates']

        p_mel   = torch.sigmoid(out['mel']).squeeze(1)
        p_cqt   = torch.sigmoid(out['cqt']).squeeze(1)
        p_phase = torch.sigmoid(out['phase']).squeeze(1)
        scores  = (p_mel * gates[:, 0] + p_cqt * gates[:, 1] + p_phase * gates[:, 2])

        # Raw logit from fused score for temperature scaling (approximated)
        import math
        logits  = torch.log(scores.clamp(1e-6, 1-1e-6) / (1 - scores.clamp(1e-6, 1-1e-6)))

        # Oracle predictions
        if oracle_clf is not None:
            oracle_np    = batch['oracle_ft'].numpy()
            oracle_norm  = oracle_scaler.transform(oracle_np)
            oracle_preds = oracle_clf.predict(oracle_norm)
            oracle_probs = oracle_clf.predict_proba(oracle_norm).max(axis=1)
            oracle_names = [CODEC_MAP.get(int(p_), 'Unknown') for p_ in oracle_preds]
        else:
            oracle_names = ['Unknown'] * len(scores)
            oracle_probs = [0.33]      * len(scores)

        for j in range(len(scores)):
            records.append({
                'score':        float(scores[j].item()),
                'logit':        float(logits[j].item()),
                'label':        batch['label'][j],
                'codec':        batch['codec'][j],
                'oracle_pred':  oracle_names[j] if isinstance(oracle_names, list) else oracle_names[j],
                'oracle_prob':  float(oracle_probs[j]) if hasattr(oracle_probs, '__len__') else 0.33,
            })

        del m, c, p
        if bi % 100 == 0:
            gc.collect()
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    log(f'{split_name} complete: {len(df):,} samples in {time.time()-t0:.1f}s')

    # Quick metrics
    if df['label'].nunique() == 2:
        try:
            auc_val = roc_auc_score(df['label'], df['score'])
            fpr, tpr, thrs = roc_curve(df['label'], df['score'])
            fnr = 1 - tpr
            idx = int(np.nanargmin(np.abs(fpr - fnr)))
            eer = float(fpr[idx]) * 100
            log(f'  AUC={auc_val:.4f}  EER={eer:.2f}%')
        except Exception as e:
            log(f'  Metrics error: {e}')

    return df


# ── Run on TEST set ────────────────────────────────────────────────────────────
df_test = run_inference(TEST_MANIFEST, 'test', max_samples=None)
df_test.to_csv('/kaggle/working/test_scores.csv', index=False)
log(f'Saved test_scores.csv ({len(df_test):,} rows)')
print(df_test.head())
"""

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CELL_VAL = """
# ── Run on VAL set (needed for temperature scaling — Task 2.1) ─────────────────
if VAL_MANIFEST:
    df_val = run_inference(VAL_MANIFEST, 'val', max_samples=None)
    df_val.to_csv('/kaggle/working/val_logits.csv', index=False)
    log(f'Saved val_logits.csv ({len(df_val):,} rows)')
else:
    log('WARNING: val manifest not found — val_logits.csv not generated')

log('')
log('=' * 65)
log('PHASE 8 SCORE EXTRACTION COMPLETE')
log('')
log('Download from Kaggle Output panel:')
log('  test_scores.csv   → Results/phase8outputs/test_scores.csv')
log('  val_logits.csv    → Results/phase8outputs/val_logits.csv')
log('')
log('Then locally run:')
log('  python scripts/threshold_sweep.py')
log('  python scripts/temperature_scaling.py')
log('=' * 65)
"""

# ── Build notebook ─────────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "cells": [
        _md_cell(
            "# CIA-FG Phase 8 — Score Extraction Notebook\n\n"
            "Extracts per-sample scores from the **test + val sets** for Phase 8 analysis.\n\n"
            "**Same datasets as Phase 7. No path changes needed.** "
            "Just attach your existing Kaggle datasets and run all cells.\n\n"
            "**Outputs** (download from Output panel):\n"
            "- `test_scores.csv` → `Results/phase8outputs/test_scores.csv`\n"
            "- `val_logits.csv`  → `Results/phase8outputs/val_logits.csv`"
        ),
        _code_cell(CELL_SETUP),
        _code_cell(CELL_DISCOVER),
        _code_cell(CELL_MODEL),
        _code_cell(CELL_DATASET),
        _code_cell(CELL_INFER),
        _code_cell(CELL_VAL),
    ],
}

out_path = Path(__file__).resolve().parent.parent / "notebooks" / "kaggle_phase8_score_extraction.ipynb"
with open(out_path, "w") as f:
    json.dump(notebook, f, indent=2)

print(f"Notebook generated: {out_path}")
