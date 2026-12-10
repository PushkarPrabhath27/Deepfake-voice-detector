"""
Phase 4b Kaggle Notebook Generator
EER-Proportional Loss Weighting + G711a Guard + Soft Codec Sampling
Run: python notebooks/gen_phase4b_eer_weighted.py
"""
import json
import textwrap

OUT = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase4b_eer_weighted.ipynb"


def code_cell(src: str) -> dict:
    src = textwrap.dedent(src).lstrip("\n")
    return {"cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": src}


def md_cell(src: str) -> dict:
    src = textwrap.dedent(src).lstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": src}


cells = []

# ─── HEADER ───────────────────────────────────────────────────────────────────
cells.append(md_cell("""
    # CIA-FG Phase 4b: EER-Proportional Codec Balancing
    ## Three Novel Components to Fix Per-Codec Disparity

    **Problem (Phase 3 results):**
    | Codec  | EER   | Issue |
    |--------|-------|-------|
    | G711a  | 4.1%  | Good (85% of data) |
    | AMR-NB | 18.4% | ❌ Poor |
    | G711u  | 19.5% | ❌ Poor |
    | Opus   | 16.1% | ❌ Poor |

    **Why Phase 4a failed:** Full balanced sampling (G711a→20% of batches) caused
    catastrophic forgetting. `CODEC_LOSS_WEIGHT=3.0` was 6× too aggressive.

    **Phase 4b Fixes:**
    1. **EER-Proportional Loss Weighting**: AMR-NB samples get 4.5× higher detection
       loss than G711a — directly targets the EER gap without changing representation.
    2. **G711a Guard**: If G711a EER exceeds 5.5%, auto-reduce codec loss weight.
    3. **Soft Codec Sampling**: G711a stays at 55% (not 20%). Minority codecs bumped
       to 10-15% each.

    **Data Setup:** Add `deepfake-phase1` + Phase 2 notebook output (`best_model.pt`)
"""))

# ─── CELL 1: UNBUFFER ─────────────────────────────────────────────────────────
cells.append(code_cell("""
    import os, sys
    os.environ['PYTHONUNBUFFERED'] = '1'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print('KERNEL ALIVE — Phase 4b EER-Weighted Training', flush=True)
"""))

# ─── CELL 2: IMPORTS ──────────────────────────────────────────────────────────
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
        log(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"""))

# ─── CELL 3: AUTO-DISCOVERY ───────────────────────────────────────────────────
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
        log('ERROR — Resources not found. Listing /kaggle/input:')
        for dp, dn, fn in os.walk('/kaggle/input'):
            if fn:
                log(f'  {dp}: {fn[:5]}')
        raise FileNotFoundError('Missing data or model. Check Kaggle inputs.')

    log(f'  Model size: {os.path.getsize(MODEL_PATH)/1e6:.1f} MB')
    log('All resources found.')
"""))

# ─── CELL 4: ARCHITECTURE ─────────────────────────────────────────────────────
cells.append(code_cell("""
    # Exact architecture — matches best_model.pt (verified from checkpoint keys in Phase 3)
    class TransformerBranch(nn.Module):
        def __init__(self, in_ch, freq_bins, d=256):
            super().__init__()
            self.proj       = nn.Sequential(nn.Linear(freq_bins * in_ch, d), nn.LayerNorm(d))
            self.pos_enc    = nn.Parameter(torch.randn(1, 201, d) * 0.02)
            self.layers     = nn.ModuleList([
                nn.TransformerEncoderLayer(d, 8, d*4, 0.1, batch_first=True, activation='gelu')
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
            codec = self.codec_clf(torch.cat([fm, fc, fp], dim=-1))
            gate  = self.gating(F.softmax(codec / 0.1, dim=-1))   # T=0.1
            return {'mel': lm, 'cqt': lc, 'phase': lp, 'codec': codec, 'gates': gate}


    CODEC_MAP     = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}
    CODEC_IDX_MAP = {v: k for k, v in CODEC_MAP.items()}

    # ── EER-Proportional Loss Weights (from Phase 3 measurements) ────────────
    # Higher EER → harder samples → higher detection loss weight per sample
    # G711a is the reference (weight=1.0). Cap at 5.0 to prevent instability.
    PHASE3_EER = {'G711a': 4.11, 'AMR-NB': 18.43, 'G711u': 19.47, 'Opus': 16.12, 'GSM-FR': 0.01}
    REF_EER    = PHASE3_EER['G711a']
    EER_WEIGHTS_BY_IDX = {
        CODEC_IDX_MAP[name]: min(eer / REF_EER, 5.0)
        for name, eer in PHASE3_EER.items()
    }
    log('EER-Proportional sample weights:')
    for idx, w in sorted(EER_WEIGHTS_BY_IDX.items()):
        log(f'  {CODEC_MAP[idx]:8s}: {w:.2f}x')
"""))

# ─── CELL 5: DATASET + SOFT SAMPLER ──────────────────────────────────────────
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
            log(f'  Loaded {len(self.data):,} | codec dist: {counts}')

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
                return {'mel': mel, 'cqt': cqt, 'phase': ph,
                        'label': item['label'], 'codec_label': item['codec_label']}
            except Exception:
                return None


    log('Loading datasets...')
    train_ds = CodecDataset(f'{DATA_ROOT}/manifests/train.json', DATA_ROOT)
    val_ds   = CodecDataset(f'{DATA_ROOT}/manifests/val.json',   DATA_ROOT)

    # ── SOFT CODEC SAMPLER ───────────────────────────────────────────────────
    # Target proportions: G711a stays dominant at 55%, minority codecs each ~10-15%
    # This prevents the catastrophic forgetting of Phase 4a (where G711a→20%).
    SOFT_TARGET = {
        CODEC_IDX_MAP['G711a']:  0.55,   # keep dominant — was naturally 85%
        CODEC_IDX_MAP['AMR-NB']: 0.15,   # was ~7%
        CODEC_IDX_MAP['G711u']:  0.12,   # was ~2%
        CODEC_IDX_MAP['Opus']:   0.10,   # was ~5%
        CODEC_IDX_MAP['GSM-FR']: 0.08,   # was ~1%
    }
    codec_counts   = Counter(d['codec_label'] for d in train_ds.data)
    natural_total  = len(train_ds.data)
    sample_weights = []
    for d in train_ds.data:
        cid       = d['codec_label']
        natural_p = codec_counts[cid] / natural_total
        target_p  = SOFT_TARGET.get(cid, natural_p)
        weight    = target_p / (natural_p + 1e-8)
        sample_weights.append(weight)

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_ld = DataLoader(train_ds, batch_size=64, sampler=sampler,
                          num_workers=2, pin_memory=True, collate_fn=safe_collate)
    val_ld   = DataLoader(val_ds,   batch_size=128, num_workers=2,
                          pin_memory=True, collate_fn=safe_collate)
    log(f'Loaders ready — Train: {len(train_ds):,} | Val: {len(val_ds):,}')
    log('Soft sampler: G711a~55%, AMR-NB~15%, G711u~12%, Opus~10%, GSM-FR~8%')
"""))

# ─── CELL 6: LOAD + FREEZE ────────────────────────────────────────────────────
cells.append(code_cell("""
    log('Loading Phase 2 best_model.pt...')
    model = DeepFakeDetector().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))

    # Freeze transformer branches — protect Phase 2 learned representations
    frozen_mods = [model.mel_b, model.cqt_b, model.pha_b]
    for mod in frozen_mods:
        for param in mod.parameters():
            param.requires_grad = False

    # Train codec_clf + gating only
    trainable_params = (
        list(model.codec_clf.parameters()) +
        list(model.gating.parameters())
    )
    total_n     = sum(p.numel() for p in model.parameters())
    trainable_n = sum(p.numel() for p in trainable_params)
    log(f'Total params      : {total_n:,}')
    log(f'Frozen params     : {total_n - trainable_n:,}  (branches protected)')
    log(f'Trainable params  : {trainable_n:,}  (codec_clf + gating)')

    # Build G711a-only validation subset for the guard mechanism
    g711a_idx    = CODEC_IDX_MAP['G711a']
    g711a_subset = [d for d in val_ds.data if d['codec_label'] == g711a_idx]
    log(f'G711a guard subset: {len(g711a_subset):,} samples')
"""))

# ─── CELL 7: TRAINING LOOP ────────────────────────────────────────────────────
cells.append(code_cell("""
    # === Training Configuration ===
    ce_loss           = nn.CrossEntropyLoss()
    codec_loss_weight = 0.5   # Conservative — EER weighting does the heavy lifting
    GUARD_THRESHOLD   = 5.5   # G711a EER % above which we reduce codec_loss_weight
    SAVE_PATH         = '/kaggle/working/phase4b_model.pt'

    optimizer = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12, eta_min=1e-6)

    best_val_eer  = 1.0
    patience_ctr  = 0
    PATIENCE      = 5
    history       = []

    log('Starting Phase 4b EER-Weighted Fine-Tuning...')
    log(f'  Base codec_loss_weight : {codec_loss_weight}')
    log(f'  G711a guard threshold  : <{GUARD_THRESHOLD}%')
    log(f'  LR                     : 5e-5')
    log('')


    def compute_eer_for_subset(model_ref, subset_data):
        '''Compute EER on a specific codec subset (for guard mechanism).'''
        model_ref.eval()
        pairs = []
        for item in subset_data:
            try:
                with np.load(item['spec_path']) as npz:
                    mel = torch.tensor(npz['mel']).float().unsqueeze(0).to(DEVICE)
                    cqt = torch.tensor(npz['cqt']).float().unsqueeze(0).to(DEVICE)
                    ph  = torch.tensor(npz['phase']).float().unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    out  = model_ref(mel, cqt, ph)
                    g    = out['gates']
                    prob = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                            torch.sigmoid(out['cqt']) * g[:, 1:2] +
                            torch.sigmoid(out['phase']) * g[:, 2:3]).item()
                if np.isfinite(prob):
                    pairs.append((prob, item['label']))
            except Exception:
                continue
        if len(pairs) < 10:
            return 1.0
        probs, labels = zip(*pairs)
        fpr, tpr, _  = roc_curve(list(labels), list(probs))
        return float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])


    for epoch in range(1, 13):
        model.train()
        for mod in frozen_mods:
            mod.eval()   # Dropout off in frozen branches

        total_loss = 0.0
        cod_c = 0
        cod_t = 0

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

                # Gated fused probability
                g          = out['gates']
                prob_fused = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                              torch.sigmoid(out['cqt']) * g[:, 1:2] +
                              torch.sigmoid(out['phase']) * g[:, 2:3]).squeeze(1)
                prob_fused = prob_fused.clamp(1e-7, 1 - 1e-7)

                # ── EER-PROPORTIONAL SAMPLE WEIGHTING ──────────────────────
                # Each sample gets a weight based on its codec's Phase 3 EER.
                # Harder codecs (higher EER) → higher loss weight → stronger gradient.
                sample_w = torch.tensor(
                    [EER_WEIGHTS_BY_IDX.get(int(ci), 1.0) for ci in clbl],
                    device=DEVICE, dtype=torch.float32
                )
                det_loss = F.binary_cross_entropy(prob_fused, lbl,
                                                   weight=sample_w, reduction='mean')
                cod_loss = ce_loss(out['codec'], clbl)
                loss     = det_loss + codec_loss_weight * cod_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()

                total_loss += loss.item()
                cod_c      += (out['codec'].argmax(1) == clbl).sum().item()
                cod_t      += len(clbl)

            except Exception as ex:
                log(f'  [WARN] Batch {i}: {ex}')
                continue

        scheduler.step()
        tr_acc = cod_c / max(cod_t, 1)

        # ── VALIDATE ───────────────────────────────────────────────────────
        model.eval()
        val_pairs      = []
        val_c_correct  = 0
        val_c_total    = 0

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
                    val_c_correct += (out['codec'].argmax(1) == batch['codec'].to(DEVICE)).sum().item()
                    val_c_total   += len(batch['codec'])
                except Exception:
                    continue

        if len(val_pairs) < 10:
            log(f'Epoch {epoch:02d} | [WARN] Too few val samples')
            continue

        probs_v, labels_v = zip(*val_pairs)
        fpr, tpr, _ = roc_curve(list(labels_v), list(probs_v))
        val_eer     = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])
        val_acc     = val_c_correct / max(val_c_total, 1)
        avg_loss    = total_loss / max(len(train_ld), 1)

        # ── G711a GUARD MECHANISM ──────────────────────────────────────────
        # Run on a random 500-sample G711a subset for speed
        guard_subset  = g711a_subset[:500]
        g711a_eer     = compute_eer_for_subset(model, guard_subset) * 100
        guard_action  = ''
        if g711a_eer > GUARD_THRESHOLD and codec_loss_weight > 0.1:
            codec_loss_weight = round(codec_loss_weight - 0.1, 2)
            guard_action = f' [GUARD] G711a={g711a_eer:.1f}%>threshold → codec_w={codec_loss_weight}'

        log(f'Epoch {epoch:02d} | Loss={avg_loss:.4f} | '
            f'Tr.CodecAcc={tr_acc:.1%} | Val.CodecAcc={val_acc:.1%} | '
            f'Val.EER={val_eer:.2%} | G711a.EER={g711a_eer:.1f}%{guard_action}')

        history.append({
            'epoch': epoch, 'val_eer': val_eer, 'g711a_eer': g711a_eer,
            'val_acc': val_acc, 'codec_loss_weight': codec_loss_weight,
        })

        if val_eer < best_val_eer:
            best_val_eer = val_eer
            torch.save(model.state_dict(), SAVE_PATH)
            log(f'  [SAVED] Best val EER = {best_val_eer:.2%}')
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                log(f'Early stopping at epoch {epoch}.')
                break

        # Re-enter train mode after guard evaluation
        model.train()
        for mod in frozen_mods:
            mod.eval()

    log('')
    log(f'Training done. Best overall EER: {best_val_eer:.2%}')
    log(f'Saved → {SAVE_PATH}')
"""))

# ─── CELL 8: PER-CODEC ANALYSIS ───────────────────────────────────────────────
cells.append(code_cell("""
    log('Loading best Phase 4b model...')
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

    df = pd.DataFrame(full_results).reset_index(drop=True)
    fpr, tpr, _ = roc_curve(df['label'], df['prob'])
    eer_new     = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))]) * 100
    auc_new     = auc(fpr, tpr)
    avg_conf    = df['codec_conf'].mean()
    gate_div    = df[['gate_mel', 'gate_cqt', 'gate_pha']].std().mean()

    log('=' * 65)
    log('PHASE 4b FINAL RESULTS')
    log(f'  Overall EER      : {eer_new:.2f}%  (Phase 3 = 7.57%)')
    log(f'  AUC              : {auc_new:.4f}  (Phase 3 = 0.9770)')
    log(f'  Codec confidence : {avg_conf:.4f}  (Phase 3 = 0.2245)')
    log(f'  Gate diversity   : {gate_div:.5f}  (Phase 3 = 0.001)')
    log('=' * 65)

    BEFORE = {'G711a': 4.11, 'AMR-NB': 18.43, 'G711u': 19.47, 'Opus': 16.12, 'GSM-FR': 0.00}
    eer_after = {}
    log('')
    log('Per-Codec EER (Phase 3 → Phase 4b):')
    for cname in sorted(df['codec'].unique()):
        sub = df[df['codec'] == cname]
        if sub['label'].nunique() < 2:
            continue
        f2, t2, _ = roc_curve(sub['label'], sub['prob'])
        ec = float(f2[np.nanargmin(np.abs(f2 - (1 - t2)))]) * 100
        eer_after[cname] = ec
        bef    = BEFORE.get(cname, 0.0)
        delta  = ec - bef
        symbol = 'IMPROVED' if delta < 0 else 'REGRESSED'
        log(f'  {cname:8s}: {bef:.1f}% → {ec:.1f}%  ({delta:+.1f}%)  [{symbol}]')
"""))

# ─── CELL 9: PLOTS ────────────────────────────────────────────────────────────
cells.append(code_cell("""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- Plot 1: Training history ---
    hist_df = pd.DataFrame(history)
    axes[0].plot(hist_df['epoch'], hist_df['val_eer'] * 100, 'b-o', label='Overall EER')
    axes[0].plot(hist_df['epoch'], hist_df['g711a_eer'], 'r-s', label='G711a EER (guard)')
    axes[0].axhline(7.57, linestyle='--', color='gray', alpha=0.7, label='Phase 3 EER (7.57%)')
    axes[0].axhline(5.5,  linestyle=':', color='red', alpha=0.7, label='G711a guard (5.5%)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('EER (%)')
    axes[0].set_title('Training History')
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.3)

    # --- Plot 2: Per-codec EER before vs after ---
    codec_names = sorted(eer_after.keys())
    before_vals = [BEFORE.get(c, 0) for c in codec_names]
    after_vals  = [eer_after.get(c, 0) for c in codec_names]
    x = np.arange(len(codec_names))
    w = 0.35
    axes[1].bar(x - w/2, before_vals, w, label='Phase 3', color='#e74c3c', alpha=0.85)
    axes[1].bar(x + w/2, after_vals,  w, label='Phase 4b', color='#2ecc71', alpha=0.85)
    axes[1].axhline(8.0, linestyle='--', color='navy', alpha=0.6, label='8% target')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(codec_names)
    axes[1].set_ylabel('EER (%)')
    axes[1].set_title('Per-Codec EER: Phase 3 → Phase 4b')
    axes[1].legend()
    for xi, (bv, av) in enumerate(zip(before_vals, after_vals)):
        axes[1].text(xi - w/2, bv + 0.3, f'{bv:.1f}', ha='center', fontsize=8)
        axes[1].text(xi + w/2, av + 0.3, f'{av:.1f}', ha='center', fontsize=8)

    # --- Plot 3: Gating heatmap ---
    gate_rows = []
    for cname in sorted(df['codec'].unique()):
        s = df[df['codec'] == cname]
        gate_rows.append({'Codec': cname,
                          'Mel':   round(s['gate_mel'].mean(), 3),
                          'CQT':   round(s['gate_cqt'].mean(), 3),
                          'Phase': round(s['gate_pha'].mean(), 3)})
    gdf = pd.DataFrame(gate_rows).set_index('Codec')[['Mel', 'CQT', 'Phase']]
    sns.heatmap(gdf, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[2], linewidths=0.5)
    axes[2].set_title('Phase 4b: Gating Matrix')

    plt.suptitle(f'Phase 4b Results — Overall EER: {eer_new:.2f}%', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('/kaggle/working/phase4b_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    log('Saved phase4b_results.png')
    log('PHASE 4b COMPLETE.')
"""))

# ─── ASSEMBLE ─────────────────────────────────────────────────────────────────
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, indent=2)

print(f"SUCCESS → {OUT}")
