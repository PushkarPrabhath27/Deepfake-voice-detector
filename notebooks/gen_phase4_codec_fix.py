"""
Phase 4 Kaggle Notebook Generator — Clean Pattern
Uses triple-quoted strings per cell. No string-array mess.
Run: python notebooks/gen_phase4_codec_fix.py
"""
import json
import textwrap

OUT = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase4_codec_fix.ipynb"

def code_cell(src: str) -> dict:
    """Create a code cell from a dedented triple-quoted string."""
    src = textwrap.dedent(src).lstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }

def md_cell(src: str) -> dict:
    src = textwrap.dedent(src).lstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": src}

# ===========================================================================
cells = []

# ---- 0: HEADER ----
cells.append(md_cell("""
    # CIA-FG Phase 4: Codec Classifier Fine-Tuning
    ## Goal: Fix Frozen Gating + AMR-NB/G711u Weakness

    **Problem** diagnosed in Phase 3:
    - Codec classifier confidence: **0.22** (near-random — should be >0.7)
    - Gate diversity: **0.001** (frozen — same weights for every codec)
    - AMR-NB EER: **18.4%** | G711u EER: **19.5%**

    **Strategy**: Freeze transformer branches (safe-guard 7.57% EER).
    Retrain ONLY `codec_clf` + `gating` with **3× codec loss weight** + balanced sampler.

    ### Setup Before Running:
    1. Attach `deepfake-phase1` dataset
    2. Click **+ Add Data → Notebook Output** → find your Phase 2 run → Add (for `best_model.pt`)
    3. Run All  ▶
"""))

# ---- 1: UNBUFFER (must be first code cell) ----
cells.append(code_cell("""
    import os, sys
    os.environ['PYTHONUNBUFFERED'] = '1'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print('KERNEL ALIVE — Phase 4 Codec Fix', flush=True)
"""))

# ---- 2: IMPORTS ----
cells.append(code_cell("""
    import json, time, datetime, warnings
    from pathlib import Path
    from collections import Counter

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    from sklearn.metrics import roc_curve, auc

    warnings.filterwarnings('ignore')


    def log(msg):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        print(f'[{ts}] {msg}', flush=True)


    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log(f'Device: {DEVICE} | PyTorch: {torch.__version__}')
    if DEVICE.type == 'cuda':
        log(f'GPU: {torch.cuda.get_device_name(0)}')
"""))

# ---- 3: AUTO-DISCOVERY ----
cells.append(code_cell("""
    DATA_ROOT, MODEL_PATH = None, None
    log('Scanning /kaggle/input...')

    for dirpath, dirnames, filenames in os.walk('/kaggle/input'):
        if DATA_ROOT is None and 'train.json' in filenames and 'manifests' in dirpath:
            DATA_ROOT = dirpath.replace('/manifests', '')
            log(f'  Data root : {DATA_ROOT}')
        if MODEL_PATH is None and 'best_model.pt' in filenames:
            MODEL_PATH = os.path.join(dirpath, 'best_model.pt')
            log(f'  Model     : {MODEL_PATH}')
        if DATA_ROOT and MODEL_PATH:
            break

    if DATA_ROOT is None or MODEL_PATH is None:
        log('ERROR — Cannot find all required files. Listing /kaggle/input:')
        for dirpath, dirnames, filenames in os.walk('/kaggle/input'):
            if filenames:
                log(f'  {dirpath}: {filenames[:5]}')
        raise FileNotFoundError('Missing data or model. Re-check inputs.')

    model_mb = os.path.getsize(MODEL_PATH) / 1e6
    log(f'  Model size: {model_mb:.1f} MB')
    log('All resources found.')
"""))

# ---- 4: ARCHITECTURE ----
cells.append(code_cell("""
    # Exact architecture matching best_model.pt (reconstructed from checkpoint keys in Phase 3)
    class TransformerBranch(nn.Module):
        def __init__(self, in_ch, freq_bins, d=256):
            super().__init__()
            self.proj       = nn.Sequential(nn.Linear(freq_bins * in_ch, d), nn.LayerNorm(d))
            self.pos_enc    = nn.Parameter(torch.randn(1, 201, d) * 0.02)
            self.layers     = nn.ModuleList([
                nn.TransformerEncoderLayer(d, 8, d * 4, 0.1, batch_first=True, activation='gelu')
                for _ in range(4)
            ])
            self.final_norm = nn.LayerNorm(d)
            self.clf        = nn.Linear(d, 1)

        def forward(self, x, feat=False):
            B, C, F, T = x.shape
            x = self.proj(x.permute(0, 3, 1, 2).reshape(B, T, -1)) + self.pos_enc
            for layer in self.layers:
                x = layer(x)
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
            fm = self.mel_b(m, True)
            fc = self.cqt_b(c, True)
            fp = self.pha_b(p, True)
            lm, lc, lp = self.mel_b.clf(fm), self.cqt_b.clf(fc), self.pha_b.clf(fp)
            codec  = self.codec_clf(torch.cat([fm, fc, fp], dim=-1))
            gate   = self.gating(F.softmax(codec / 0.1, dim=-1))  # T=0.1
            return {'mel': lm, 'cqt': lc, 'phase': lp, 'codec': codec, 'gates': gate}


    CODEC_MAP = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}
    log('Architecture defined.')
"""))

# ---- 5: DATASET + BALANCED SAMPLER ----
cells.append(code_cell("""
    def safe_collate(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return {
            'mel':   torch.stack([torch.tensor(b['mel'])   for b in batch]),
            'cqt':   torch.stack([torch.tensor(b['cqt'])   for b in batch]),
            'phase': torch.stack([torch.tensor(b['phase']) for b in batch]),
            'label': torch.FloatTensor([b['label']       for b in batch]),
            'codec': torch.LongTensor([b['codec_label']  for b in batch]),
        }


    class CodecDataset(Dataset):
        def __init__(self, manifest_path, root):
            with open(manifest_path) as f:
                self.data = json.load(f)
            for d in self.data:
                d['spec_path'] = d['spec_path'].replace('/kaggle/working/', root + '/')
            counts = dict(Counter(d['codec_label'] for d in self.data))
            log(f'  Loaded {len(self.data):,} samples | codec dist: {counts}')

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            item = self.data[idx]
            try:
                with np.load(item['spec_path']) as npz:
                    mel = npz['mel'].astype('float32')
                    cqt = npz['cqt'].astype('float32')
                    ph  = npz['phase'].astype('float32')
                if not (np.isfinite(mel).all() and np.isfinite(cqt).all() and np.isfinite(ph).all()):
                    return None
                return {
                    'mel': mel, 'cqt': cqt, 'phase': ph,
                    'label': item['label'], 'codec_label': item['codec_label'],
                }
            except Exception:
                return None


    log('Loading datasets...')
    train_ds = CodecDataset(f'{DATA_ROOT}/manifests/train.json', DATA_ROOT)
    val_ds   = CodecDataset(f'{DATA_ROOT}/manifests/val.json',   DATA_ROOT)

    # Codec-balanced sampler: each codec gets equal representation
    codec_counts   = Counter(d['codec_label'] for d in train_ds.data)
    max_count      = max(codec_counts.values())
    sample_weights = [max_count / codec_counts[d['codec_label']] for d in train_ds.data]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_ld = DataLoader(train_ds, batch_size=64, sampler=sampler,
                          num_workers=2, pin_memory=True, collate_fn=safe_collate)
    val_ld   = DataLoader(val_ds,   batch_size=128, num_workers=2,
                          pin_memory=True, collate_fn=safe_collate)
    log(f'Loaders ready — Train: {len(train_ds):,} | Val: {len(val_ds):,}')
"""))

# ---- 6: LOAD + FREEZE ----
cells.append(code_cell("""
    log('Loading Phase 2 weights...')
    model = DeepFakeDetector().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))

    # Freeze transformer branches — protect the 7.57% EER
    frozen_mods = [model.mel_b, model.cqt_b, model.pha_b]
    for mod in frozen_mods:
        for param in mod.parameters():
            param.requires_grad = False

    # Only update codec_clf + gating
    trainable_params = (
        list(model.codec_clf.parameters()) +
        list(model.gating.parameters())
    )
    total_n    = sum(p.numel() for p in model.parameters())
    trainable_n = sum(p.numel() for p in trainable_params)

    log(f'Total params      : {total_n:,}')
    log(f'Frozen params     : {total_n - trainable_n:,}  (mel_b + cqt_b + pha_b)')
    log(f'Trainable params  : {trainable_n:,}  (codec_clf + gating only)')
"""))

# ---- 7: FINE-TUNING ----
cells.append(code_cell("""
    # === Loss Setup ===
    # NOTE: prob_fused is already sigmoid-activated [0,1],
    # so we use F.binary_cross_entropy (NOT BCEWithLogitsLoss which double-sigmoits).
    ce_loss           = nn.CrossEntropyLoss()
    CODEC_LOSS_WEIGHT = 3.0   # Was 0.5 in Phase 2 — 3x forces codec head to learn

    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=1e-6)

    SAVE_PATH           = '/kaggle/working/phase4_model.pt'
    best_codec_acc = 0.0
    patience_ctr   = 0
    PATIENCE       = 4

    log('Starting Phase 4 fine-tuning...')
    log(f'Codec loss weight = {CODEC_LOSS_WEIGHT}x  (Phase 2 used 0.5x)')
    log('')

    for epoch in range(1, 9):
        # ---- TRAIN ----
        model.train()
        for mod in frozen_mods:
            mod.eval()  # Keep dropout off inside frozen branches

        total_loss = 0.0
        cod_correct = 0
        cod_total   = 0

        for i, batch in enumerate(train_ld):
            if batch is None:
                continue
            try:
                m    = batch['mel'].to(DEVICE).float()
                c    = batch['cqt'].to(DEVICE).float()
                p    = batch['phase'].to(DEVICE).float()
                lbl  = batch['label'].to(DEVICE).float()
                clbl = batch['codec'].to(DEVICE).long()

                optimizer.zero_grad()
                out  = model(m, c, p)

                # Gated fused probability (already [0,1] after sigmoid)
                g          = out['gates']
                p_mel      = torch.sigmoid(out['mel'])
                p_cqt      = torch.sigmoid(out['cqt'])
                p_phase    = torch.sigmoid(out['phase'])
                prob_fused = (p_mel * g[:, 0:1] +
                              p_cqt * g[:, 1:2] +
                              p_phase * g[:, 2:3]).squeeze(1)
                prob_fused = prob_fused.clamp(1e-7, 1 - 1e-7)   # Avoid log(0)

                det_loss = F.binary_cross_entropy(prob_fused, lbl)
                cod_loss = ce_loss(out['codec'], clbl)
                loss     = det_loss + CODEC_LOSS_WEIGHT * cod_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

                total_loss  += loss.item()
                cod_correct += (out['codec'].argmax(1) == clbl).sum().item()
                cod_total   += len(clbl)

            except Exception as ex:
                log(f'  [WARN] Batch {i}: {ex}')
                continue

        scheduler.step()
        tr_acc = cod_correct / max(cod_total, 1)

        # ---- VALIDATE ----
        model.eval()
        val_pairs      = []
        val_cod_correct = 0
        val_cod_total   = 0

        with torch.no_grad():
            for batch in val_ld:
                if batch is None:
                    continue
                try:
                    m   = batch['mel'].to(DEVICE).float()
                    c   = batch['cqt'].to(DEVICE).float()
                    p   = batch['phase'].to(DEVICE).float()
                    out = model(m, c, p)
                    g   = out['gates']
                    prob = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                            torch.sigmoid(out['cqt']) * g[:, 1:2] +
                            torch.sigmoid(out['phase']) * g[:, 2:3]).squeeze(1)

                    for pr, lb in zip(prob.cpu().tolist(), batch['label'].tolist()):
                        if np.isfinite(pr):
                            val_pairs.append((float(pr), int(lb)))

                    val_cod_correct += (out['codec'].argmax(1) == batch['codec'].to(DEVICE)).sum().item()
                    val_cod_total   += len(batch['codec'])
                except Exception:
                    continue

        if len(val_pairs) < 10:
            log(f'Epoch {epoch:02d} | [WARN] Too few val samples, skipping EER')
            continue

        probs_v, labels_v = zip(*val_pairs)
        fpr, tpr, _  = roc_curve(list(labels_v), list(probs_v))
        eer          = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])
        val_cod_acc  = val_cod_correct / max(val_cod_total, 1)
        avg_loss     = total_loss / max(len(train_ld), 1)

        log(f'Epoch {epoch:02d} | Loss={avg_loss:.4f} | '
            f'Tr.CodecAcc={tr_acc:.1%} | Val.CodecAcc={val_cod_acc:.1%} | EER={eer:.2%}')

        if val_cod_acc > best_codec_acc:
            best_codec_acc = val_cod_acc
            torch.save(model.state_dict(), SAVE_PATH)
            log(f'  [SAVED] New best codec acc = {best_codec_acc:.1%}')
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                log(f'Early stopping at epoch {epoch}.')
                break

    log('')
    log(f'Fine-tuning complete. Best codec acc: {best_codec_acc:.1%}')
    log(f'Saved → {SAVE_PATH}')
"""))

# ---- 8: POST-TRAINING ANALYSIS ----
cells.append(code_cell("""
    log('Loading best Phase 4 model for analysis...')
    model.load_state_dict(torch.load(SAVE_PATH, map_location=DEVICE))
    model.eval()

    full_results = []
    with torch.no_grad():
        for batch in val_ld:
            if batch is None:
                continue
            try:
                m   = batch['mel'].to(DEVICE).float()
                c   = batch['cqt'].to(DEVICE).float()
                p   = batch['phase'].to(DEVICE).float()
                out = model(m, c, p)
                g   = out['gates']

                prob = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                        torch.sigmoid(out['cqt']) * g[:, 1:2] +
                        torch.sigmoid(out['phase']) * g[:, 2:3]).squeeze(1)

                codec_pred = out['codec'].argmax(1)
                codec_conf = F.softmax(out['codec'], dim=-1).max(1).values

                for j in range(len(prob)):
                    if np.isfinite(prob[j].item()):
                        full_results.append({
                            'prob':       prob[j].item(),
                            'label':      int(batch['label'][j].item()),
                            'codec':      CODEC_MAP.get(int(codec_pred[j].item()), 'Unknown'),
                            'codec_conf': codec_conf[j].item(),
                            'gate_mel':   g[j, 0].item(),
                            'gate_cqt':   g[j, 1].item(),
                            'gate_pha':   g[j, 2].item(),
                        })
            except Exception:
                continue

    df4 = pd.DataFrame(full_results).reset_index(drop=True)

    fpr, tpr, _  = roc_curve(df4['label'], df4['prob'])
    eer_new      = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])
    auc_new      = auc(fpr, tpr)
    avg_conf     = df4['codec_conf'].mean()
    gate_div     = df4[['gate_mel', 'gate_cqt', 'gate_pha']].std().mean()

    log('=' * 60)
    log('PHASE 4 RESULTS')
    log(f'  Overall EER      : {eer_new:.2%}  (Phase 3 = 7.57%)')
    log(f'  AUC              : {auc_new:.4f}  (Phase 3 = 0.9770)')
    log(f'  Codec confidence : {avg_conf:.4f}  (Phase 3 = 0.2245 = random)')
    log(f'  Gate diversity   : {gate_div:.5f}  (Phase 3 = 0.001  = frozen)')
    log('=' * 60)
    log('')
    log('Per-Codec EER after Phase 4 fix:')

    eer_before = {'G711a': 4.11, 'GSM-FR': 0.00, 'Opus': 16.12, 'AMR-NB': 18.43, 'G711u': 19.47}
    eer_after  = {}
    for codec_name in sorted(df4['codec'].unique()):
        sub = df4[df4['codec'] == codec_name]
        if sub['label'].nunique() < 2:
            eer_after[codec_name] = 0.0
            continue
        f2, t2, _ = roc_curve(sub['label'], sub['prob'])
        eer_c = float(f2[np.nanargmin(np.abs(f2 - (1 - t2)))]) * 100
        eer_after[codec_name] = eer_c
        before = eer_before.get(codec_name, 0)
        arrow  = 'IMPROVED' if eer_c < before else 'REGRESSED'
        log(f'  {codec_name:8s}: {eer_c:.2f}%  (was {before:.2f}%)  [{arrow}]')
"""))

# ---- 9: PLOTS ----
cells.append(code_cell("""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Gating heatmap ---
    gate_rows = []
    for cname in sorted(df4['codec'].unique()):
        s = df4[df4['codec'] == cname]
        gate_rows.append({
            'Codec': cname,
            'Mel':   round(s['gate_mel'].mean(), 3),
            'CQT':   round(s['gate_cqt'].mean(), 3),
            'Phase': round(s['gate_pha'].mean(), 3),
        })
    gdf = pd.DataFrame(gate_rows).set_index('Codec')[['Mel', 'CQT', 'Phase']]
    sns.heatmap(gdf, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[0], linewidths=0.5)
    axes[0].set_title('Phase 4: Gating Matrix (After codec fix)')

    # --- Per-codec EER before vs after ---
    codec_names_sorted = sorted(eer_after.keys())
    before_vals = [eer_before.get(cn, 0) for cn in codec_names_sorted]
    after_vals  = [eer_after.get(cn, 0)  for cn in codec_names_sorted]
    x = np.arange(len(codec_names_sorted))
    w = 0.35
    axes[1].bar(x - w / 2, before_vals, w, label='Phase 3 (before)', color='#e74c3c', alpha=0.85)
    axes[1].bar(x + w / 2, after_vals,  w, label='Phase 4 (after)',  color='#2ecc71', alpha=0.85)
    axes[1].axhline(8.0, linestyle='--', color='navy', alpha=0.6, label='8% target')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(codec_names_sorted)
    axes[1].set_ylabel('EER (%)')
    axes[1].set_title('Per-Codec EER: Phase 3 vs Phase 4')
    axes[1].legend()
    for xi, (bv, av) in enumerate(zip(before_vals, after_vals)):
        axes[1].text(xi - w / 2, bv + 0.3, f'{bv:.1f}', ha='center', fontsize=8)
        axes[1].text(xi + w / 2, av + 0.3, f'{av:.1f}', ha='center', fontsize=8)

    plt.suptitle('Phase 4 Fine-Tuning Results', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('/kaggle/working/phase4_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    log('Saved phase4_results.png')
    log('PHASE 4 COMPLETE.')
"""))

# ===========================================================================
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, indent=2)

print(f"SUCCESS → {OUT}")
