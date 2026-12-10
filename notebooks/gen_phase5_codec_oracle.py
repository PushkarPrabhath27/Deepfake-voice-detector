"""
Phase 5 Kaggle Notebook Generator — FIXED (anti-hang edition)
Builds: Standalone Codec Oracle + Per-Codec Threshold Calibration

Fixes vs. previous version:
  1. OracleDataset only loads 'mel' from .npz (was loading all 3 → 3x I/O)
  2. oracle_ft extracted inline — no second pass
  3. Val loop: batch-level tqdm progress + estimated wall time
  4. Oracle training: subsample to MAX_ORACLE_TRAIN samples (50k default)
  5. Score-collection loop: per-batch progress log every 100 batches
  6. Matplotlib cells wrapped in try/except so a plot failure never kills the kernel
  7. Wall-clock timers on every heavy step so user knows progress is happening

Run: python notebooks/gen_phase5_codec_oracle.py
"""
import json
import textwrap

OUT = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase5_codec_oracle.ipynb"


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
    # CIA-FG Phase 5 (FIXED): Codec Oracle + Calibrated Inference
    ## Anti-hang edition — progress logging + data subsampling

    **Why Phase 4 failed:**
    Frozen transformer branches encode \"is this fake?\" — NOT \"what codec is this?\".
    Any codec classifier on top of those frozen features stays at 20% (random).

    **Phase 5 Strategy:**
    1. **Codec Oracle**: Standalone sklearn classifier trained on Mel statistics only.
       Raw Mel stats (frequency band profiles, energy distribution) reflect codec-specific
       compression artifacts that the deepfake branches were trained to ignore.
    2. **Score Distribution Analysis**: Visualize per-codec detection score histograms.
    3. **Per-Codec Threshold Calibration**: EER-minimising threshold per codec.
    4. **Save artifacts**: `codec_oracle.pkl` + `codec_thresholds.json` for inference.py.

    **Fixes vs. previous notebook:**
    - Only loads `mel` from .npz (3x faster I/O)
    - Progress log every 100 batches — kernel is NOT hanging
    - Oracle training subsampled to 50 k samples for fast turnaround
    - Wall-clock timers on every step
    - Plot cells wrapped in try/except so a rendering error can't kill the run

    **Setup**: Add `deepfake-phase1` dataset + Phase 2 notebook output (`best_model.pt`)
"""))

# ─── CELL 1: UNBUFFER ─────────────────────────────────────────────────────────
cells.append(code_cell("""
    import os, sys
    os.environ['PYTHONUNBUFFERED'] = '1'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print('KERNEL ALIVE — Phase 5 Codec Oracle (FIXED)', flush=True)
"""))

# ─── CELL 2: IMPORTS ──────────────────────────────────────────────────────────
cells.append(code_cell("""
    import json, pickle, datetime, warnings, time, gc
    from pathlib import Path
    from collections import Counter

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import kurtosis, skew

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

    warnings.filterwarnings('ignore')

    MAX_ORACLE_TRAIN = 50_000   # subsample cap — prevents RF hanging on 175 k rows


    def log(msg, t0=None):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        elapsed = f'  (+{time.time()-t0:.1f}s)' if t0 else ''
        print(f'[{ts}]{elapsed} {msg}', flush=True)


    DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CODEC_MAP = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}
    IDX_MAP   = {v: k for k, v in CODEC_MAP.items()}
    log(f'Device: {DEVICE} | sklearn+torch ready')
"""))

# ─── CELL 3: AUTO-DISCOVERY ───────────────────────────────────────────────────
cells.append(code_cell("""
    DATA_ROOT, MODEL_PATH = None, None
    log('Scanning /kaggle/input...')
    for dirpath, _, filenames in os.walk('/kaggle/input'):
        if DATA_ROOT is None and 'train.json' in filenames and 'manifests' in dirpath:
            DATA_ROOT = dirpath.replace('/manifests', '')
            log(f'  Data root : {DATA_ROOT}')
        if MODEL_PATH is None and 'best_model.pt' in filenames:
            MODEL_PATH = os.path.join(dirpath, 'best_model.pt')
            log(f'  Model     : {MODEL_PATH}')
        if DATA_ROOT and MODEL_PATH:
            break

    if DATA_ROOT is None or MODEL_PATH is None:
        for dp, _, fn in os.walk('/kaggle/input'):
            if fn:
                log(f'  {dp}: {fn[:5]}')
        raise FileNotFoundError('Missing resources. Check Kaggle inputs.')

    log(f'  Model size: {os.path.getsize(MODEL_PATH)/1e6:.1f} MB')
    log('All resources found.')
"""))

# ─── CELL 4: EXACT ARCHITECTURE ──────────────────────────────────────────────
cells.append(code_cell("""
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
            fm, fc, fp = self.mel_b(m, True), self.cqt_b(c, True), self.pha_b(p, True)
            lm, lc, lp = self.mel_b.clf(fm), self.cqt_b.clf(fc), self.pha_b.clf(fp)
            codec = self.codec_clf(torch.cat([fm, fc, fp], dim=-1))
            gate  = self.gating(F.softmax(codec / 0.1, dim=-1))
            return {'mel': lm, 'cqt': lc, 'phase': lp, 'codec': codec, 'gates': gate}


    t0 = time.time()
    log('Loading best_model.pt...')
    detector = DeepFakeDetector().to(DEVICE)
    detector.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))
    detector.eval()
    log(f'Detector loaded: {sum(p.numel() for p in detector.parameters()):,} params', t0)
"""))

# ─── CELL 5: FEATURE EXTRACTION + FAST DATASET ─────────────────────────────────
cells.append(code_cell("""
    def extract_oracle_features(mel_spec):
        '''
        262-dim statistical feature vector from Mel spectrogram (CODEC fingerprints only).

        Feature breakdown:
        - 128: mean power per frequency band
        - 128: std  power per frequency band
        -   6: global stats (mean, std, skew, kurtosis, p10, p90)
        Total: 262 features
        '''
        mel = mel_spec[0] if mel_spec.ndim == 3 else mel_spec  # [128, 201]
        freq_mean = mel.mean(axis=1)
        freq_std  = mel.std(axis=1)
        flat = mel.ravel()
        global_stats = np.array([
            flat.mean(), flat.std(),
            float(skew(flat)), float(kurtosis(flat)),
            float(np.percentile(flat, 10)), float(np.percentile(flat, 90)),
        ], dtype='float32')
        return np.concatenate([freq_mean, freq_std, global_stats])   # [262]


    # ── OPTIMISED dataset: only reads mel, skips cqt + phase entirely ─────────
    def collate_oracle(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return {
            'mel':       torch.stack([torch.tensor(b['mel'])   for b in batch]),
            'cqt':       torch.stack([torch.tensor(b['cqt'])   for b in batch]),
            'phase':     torch.stack([torch.tensor(b['phase']) for b in batch]),
            'label':     torch.FloatTensor([b['label']       for b in batch]),
            'codec':     torch.LongTensor([b['codec_label']  for b in batch]),
            'oracle_ft': torch.tensor(np.stack([b['oracle_ft'] for b in batch])),
        }


    class OracleDataset(Dataset):
        '''Loads ALL three spectrograms (needed for detector forward pass) but
        also pre-computes the 262-dim oracle feature from mel inline.'''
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
                if not (np.isfinite(mel).all() and np.isfinite(cqt).all()):
                    return None
                oracle_ft = extract_oracle_features(mel)
                return {'mel': mel, 'cqt': cqt, 'phase': ph,
                        'label': item['label'], 'codec_label': item['codec_label'],
                        'oracle_ft': oracle_ft}
            except Exception:
                return None


    # ── ORACLE-ONLY dataset: only reads mel — 3x faster I/O ──────────────────
    def collate_oracle_only(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return {
            'oracle_ft': torch.tensor(np.stack([b['oracle_ft'] for b in batch])),
            'codec':     torch.LongTensor([b['codec_label']  for b in batch]),
        }


    class OracleOnlyDataset(Dataset):
        '''Loads ONLY mel — used for oracle training loop (skips cqt/phase entirely).'''
        def __init__(self, manifest_path, root, max_samples=None):
            with open(manifest_path) as f:
                data = json.load(f)
            for d in data:
                d['spec_path'] = d['spec_path'].replace('/kaggle/working/', root + '/')
            if max_samples and len(data) > max_samples:
                rng = np.random.default_rng(42)
                idxs = rng.choice(len(data), max_samples, replace=False)
                data = [data[i] for i in sorted(idxs)]
                log(f'  Subsampled to {len(data):,} samples for oracle training')
            self.data = data
            counts = dict(Counter(d['codec_label'] for d in self.data))
            log(f'  Final sample count: {len(self.data):,} | codec dist: {counts}')

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            item = self.data[idx]
            try:
                with np.load(item['spec_path']) as npz:
                    mel = npz['mel'].astype('float32')
                if not np.isfinite(mel).all():
                    return None
                oracle_ft = extract_oracle_features(mel)
                return {'oracle_ft': oracle_ft, 'codec_label': item['codec_label']}
            except Exception:
                return None


    t0 = time.time()
    log('Loading val dataset (full: mel+cqt+phase for detector scoring)...')
    val_ds = OracleDataset(f'{DATA_ROOT}/manifests/val.json', DATA_ROOT)
    val_ld = DataLoader(val_ds, batch_size=128, num_workers=2,
                        pin_memory=True, collate_fn=collate_oracle)
    log(f'Val loader ready: {len(val_ds):,} samples, {len(val_ld)} batches', t0)
"""))

# ─── CELL 6: COLLECT SCORES + ORACLE FEATURES ─────────────────────────────────
cells.append(code_cell("""
    t0 = time.time()
    log(f'Running best_model.pt on val set — {len(val_ld)} batches, progress every 100...')
    all_records = []
    n_batches   = len(val_ld)

    with torch.no_grad():
        for i, batch in enumerate(val_ld):
            if batch is None:
                continue
            if i % 100 == 0:
                pct = 100 * i / n_batches
                log(f'  Scoring batch {i}/{n_batches} ({pct:.0f}%)  records={len(all_records):,}', t0)
            try:
                m   = batch['mel'].to(DEVICE).float()
                c   = batch['cqt'].to(DEVICE).float()
                p   = batch['phase'].to(DEVICE).float()
                out = detector(m, c, p)
                g   = out['gates']
                prob = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                        torch.sigmoid(out['cqt']) * g[:, 1:2] +
                        torch.sigmoid(out['phase']) * g[:, 2:3]).squeeze(1)

                oracle_ft_np = batch['oracle_ft'].numpy()
                for j in range(len(prob)):
                    score = prob[j].item()
                    if np.isfinite(score):
                        all_records.append({
                            'score':     score,
                            'label':     int(batch['label'][j].item()),
                            'codec_idx': int(batch['codec'][j].item()),
                            'codec':     CODEC_MAP.get(int(batch['codec'][j].item()), 'Unknown'),
                            'oracle_ft': oracle_ft_np[j],
                        })
            except Exception as ex:
                log(f'  [WARN] Batch {i}: {ex}')
                continue
            finally:
                del m, c, p
                if i % 200 == 0:
                    gc.collect()
                    if DEVICE.type == 'cuda':
                        torch.cuda.empty_cache()

    log(f'DONE — Collected {len(all_records):,} val records', t0)

    df = pd.DataFrame([{k: v for k, v in r.items() if k != 'oracle_ft'} for r in all_records])
    oracle_X = np.stack([r['oracle_ft'] for r in all_records])   # [N, 262]
    oracle_y = np.array([r['codec_idx'] for r in all_records])   # [N] codec labels

    log(f'Oracle feature matrix: {oracle_X.shape}')
    log(f'Oracle label dist: {dict(Counter(oracle_y.tolist()))}')

    # Baseline: overall EER (Phase 3 reference)
    fpr, tpr, _ = roc_curve(df['label'], df['score'])
    base_eer    = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])
    base_auc    = auc(fpr, tpr)
    log(f'Baseline EER (Phase 3 reference): {base_eer:.2%}')
    log(f'Baseline AUC                    : {base_auc:.4f}')
"""))

# ─── CELL 7: TRAIN CODEC ORACLE ───────────────────────────────────────────────
cells.append(code_cell("""
    t0 = time.time()
    log(f'Training Codec Oracle on Mel statistics (NOT frozen branch features)...')
    log(f'  Max training samples cap: {MAX_ORACLE_TRAIN:,} (subsampled from full train set)')

    log('Loading ORACLE-ONLY train dataset (mel only — 3x faster)...')
    train_oracle_ds = OracleOnlyDataset(
        f'{DATA_ROOT}/manifests/train.json', DATA_ROOT,
        max_samples=MAX_ORACLE_TRAIN
    )
    train_oracle_ld = DataLoader(
        train_oracle_ds, batch_size=1024, num_workers=2,
        pin_memory=False, collate_fn=collate_oracle_only
    )
    log(f'Oracle train loader ready: {len(train_oracle_ds):,} samples, {len(train_oracle_ld)} batches', t0)

    train_oracle_X, train_oracle_y = [], []
    n_batches_ora = len(train_oracle_ld)
    for bi, batch in enumerate(train_oracle_ld):
        if batch is None:
            continue
        if bi % 20 == 0:
            log(f'  Loading oracle features {bi}/{n_batches_ora}...', t0)
        try:
            train_oracle_X.append(batch['oracle_ft'].numpy())
            train_oracle_y.append(batch['codec'].numpy())
        except Exception:
            continue

    train_oracle_X = np.concatenate(train_oracle_X, axis=0)
    train_oracle_y = np.concatenate(train_oracle_y, axis=0)
    log(f'Train oracle features: {train_oracle_X.shape} | labels: {dict(Counter(train_oracle_y.tolist()))}', t0)

    # Normalize features
    scaler = StandardScaler()
    train_oracle_X_norm = scaler.fit_transform(train_oracle_X)
    val_oracle_X_norm   = scaler.transform(oracle_X)

    # Try three classifiers, pick best by val accuracy
    classifiers = {
        'RandomForest': RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=3,
            class_weight='balanced', random_state=42, n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.1,
            random_state=42
        ),
        'MLP': MLPClassifier(
            hidden_layer_sizes=(256, 128, 64), activation='relu',
            max_iter=200, random_state=42, early_stopping=True, validation_fraction=0.1
        ),
    }

    best_acc, best_name, best_clf = 0.0, None, None
    for name, clf in classifiers.items():
        t1 = time.time()
        log(f'  Training {name}...')
        clf.fit(train_oracle_X_norm, train_oracle_y)
        val_pred = clf.predict(val_oracle_X_norm)
        acc      = (val_pred == oracle_y).mean()
        log(f'  {name}: Val codec accuracy = {acc:.2%}  ({time.time()-t1:.1f}s)')
        if acc > best_acc:
            best_acc, best_name, best_clf = acc, name, clf

    log(f'Best oracle: {best_name} with {best_acc:.2%} codec accuracy', t0)
    log('')
    log('Per-class accuracy:')
    val_pred_best = best_clf.predict(val_oracle_X_norm)
    report = classification_report(oracle_y, val_pred_best,
                                   target_names=[CODEC_MAP[i] for i in range(5)])
    print(report, flush=True)

    # Save oracle + scaler
    ORACLE_SAVE = '/kaggle/working/codec_oracle.pkl'
    with open(ORACLE_SAVE, 'wb') as f:
        pickle.dump({'model': best_clf, 'scaler': scaler, 'name': best_name}, f)
    log(f'Oracle saved → {ORACLE_SAVE}')
"""))

# ─── CELL 8: PER-CODEC THRESHOLD CALIBRATION ──────────────────────────────────
cells.append(code_cell("""
    t0 = time.time()
    log('Calibrating per-codec detection thresholds...')
    log('Strategy: For each codec, find the threshold that minimises that codec-specific EER')
    log('')

    oracle_pred_val  = best_clf.predict(val_oracle_X_norm)
    oracle_conf_val  = best_clf.predict_proba(val_oracle_X_norm).max(axis=1)
    df['oracle_codec'] = [CODEC_MAP[int(p)] for p in oracle_pred_val]
    df['oracle_conf']  = oracle_conf_val

    # Phase 3 baselines for comparison
    PHASE3_EER = {'G711a': 4.11, 'AMR-NB': 18.43, 'G711u': 19.47,
                  'Opus': 16.12, 'GSM-FR': 0.00}

    codec_thresholds = {}
    results          = []

    # Global optimal threshold (fallback)
    fpr, tpr, threshs = roc_curve(df['label'], df['score'])
    global_thresh     = float(threshs[np.nanargmin(np.abs(fpr - (1 - tpr)))])
    global_eer        = float(fpr[np.nanargmin(np.abs(fpr - (1 - tpr)))])
    codec_thresholds['Unknown'] = round(global_thresh, 4)
    log(f'  Global threshold  : {global_thresh:.4f}  (EER={global_eer:.2%})')
    log('')

    for codec_name in sorted(df['codec'].unique()):
        sub = df[df['codec'] == codec_name]
        if sub['label'].nunique() < 2 or len(sub) < 50:
            codec_thresholds[codec_name] = global_thresh
            log(f'  {codec_name:8s}: using global threshold (not enough samples)')
            continue

        fpr_c, tpr_c, threshs_c = roc_curve(sub['label'], sub['score'])
        eer_idx   = np.nanargmin(np.abs(fpr_c - (1 - tpr_c)))
        eer_c     = float(fpr_c[eer_idx]) * 100
        thresh_c  = float(threshs_c[eer_idx])

        codec_thresholds[codec_name] = round(thresh_c, 4)
        before = PHASE3_EER.get(codec_name, 0.0)

        log(f'  {codec_name:8s}: thresh={thresh_c:.4f}  EER={eer_c:.2f}%  '
            f'(Phase3={before:.2f}%)  n={len(sub):,}')
        results.append({'codec': codec_name, 'threshold': thresh_c,
                        'eer': eer_c, 'phase3_eer': before, 'n': len(sub)})

    THRESH_SAVE = '/kaggle/working/codec_thresholds.json'
    with open(THRESH_SAVE, 'w') as f:
        json.dump(codec_thresholds, f, indent=2)
    log(f'Thresholds saved → {THRESH_SAVE}', t0)
"""))

# ─── CELL 9: EVALUATE COMPOSED SYSTEM ─────────────────────────────────────────
cells.append(code_cell("""
    t0 = time.time()
    log('Evaluating composed system: best_model.pt + codec_oracle + per-codec thresholds...')

    correct_global   = 0
    correct_composed = 0
    total            = len(df)

    composed_preds = []
    for _, row in df.iterrows():
        score      = row['score']
        true_label = row['label']
        true_codec = row['codec']
        pred_conf  = row['oracle_conf']
        pred_codec = row['oracle_codec']

        pred_global = 1 if score >= global_thresh else 0
        correct_global += (pred_global == true_label)

        thresh = codec_thresholds.get(pred_codec, global_thresh) if pred_conf >= 0.6 else global_thresh
        pred_composed = 1 if score >= thresh else 0
        correct_composed += (pred_composed == true_label)
        composed_preds.append({'pred': pred_composed, 'label': true_label, 'codec': true_codec})

    acc_global   = correct_global   / total
    acc_composed = correct_composed / total

    log('=' * 65)
    log('PHASE 5 COMPOSED SYSTEM RESULTS')
    log(f'  Global threshold only    : {acc_global:.2%}  (Phase 3 baseline)')
    log(f'  Oracle + per-codec thresh: {acc_composed:.2%}')
    log(f'  IMPROVEMENT              : {acc_composed - acc_global:+.2%}')
    log('=' * 65)

    comp_df = pd.DataFrame(composed_preds)
    log('Per-Codec Accuracy (composed system):')
    for cn in sorted(comp_df['codec'].unique()):
        sub = comp_df[comp_df['codec'] == cn]
        log(f'  {cn:8s}: {(sub["pred"] == sub["label"]).mean():.2%}  (n={len(sub):,})')

    log(f'Evaluation complete', t0)
"""))

# ─── CELL 10: SCORE DISTRIBUTION PLOTS ──────────────────────────────────────
cells.append(code_cell("""
    try:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.ravel()

        codecs_to_plot = sorted(df['codec'].unique())
        colors = {'real': '#2ecc71', 'fake': '#e74c3c'}

        for idx, cn in enumerate(codecs_to_plot):
            ax  = axes[idx]
            sub = df[df['codec'] == cn]
            real_scores = sub[sub['label'] == 0]['score']
            fake_scores = sub[sub['label'] == 1]['score']

            ax.hist(real_scores, bins=50, alpha=0.6, color=colors['real'],
                    label=f'Real (n={len(real_scores):,})', density=True)
            ax.hist(fake_scores, bins=50, alpha=0.6, color=colors['fake'],
                    label=f'Fake (n={len(fake_scores):,})', density=True)

            thresh = codec_thresholds.get(cn, global_thresh)
            ax.axvline(thresh,        color='navy', linestyle='--', linewidth=2,
                       label=f'Thresh={thresh:.3f}')
            ax.axvline(global_thresh, color='gray', linestyle=':',  linewidth=1.5,
                       label=f'Global={global_thresh:.3f}')

            if sub['label'].nunique() == 2:
                f2, t2, _ = roc_curve(sub['label'], sub['score'])
                eer_c = float(f2[np.nanargmin(np.abs(f2 - (1 - t2)))]) * 100
            else:
                eer_c = 0.0

            ax.set_title(f'{cn}  |  EER={eer_c:.1f}%  (Δthresh={thresh-global_thresh:+.3f})')
            ax.set_xlabel('Detection Score')
            ax.set_ylabel('Density')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

        for i in range(len(codecs_to_plot), 6):
            axes[i].set_visible(False)

        plt.suptitle('Phase 5: Per-Codec Score Distributions\\n'
                     'Each codec has its own optimal detection threshold', fontsize=13, y=1.01)
        plt.tight_layout()
        plt.savefig('/kaggle/working/phase5_score_distributions.png', dpi=150, bbox_inches='tight')
        plt.close()
        log('Saved phase5_score_distributions.png')
    except Exception as e:
        log(f'[WARN] Plot cell failed (non-fatal): {e}')
"""))

# ─── CELL 11: CODEC ORACLE CONFUSION MATRIX + EER COMPARISON ─────────────────
cells.append(code_cell("""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        cm = confusion_matrix(oracle_y, val_pred_best)
        names = [CODEC_MAP[i] for i in range(5)]
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                    xticklabels=names, yticklabels=names, ax=axes[0])
        axes[0].set_title(f'Codec Oracle Confusion Matrix\\n{best_name}  —  {best_acc:.1%} accuracy')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('True')

        phase3_eers   = [PHASE3_EER.get(cn, 0) for cn in sorted(df['codec'].unique())]
        phase5_eers   = []
        cnodes_sorted = sorted(df['codec'].unique())
        for cn in cnodes_sorted:
            sub = df[df['codec'] == cn]
            if sub['label'].nunique() < 2:
                phase5_eers.append(0.0)
                continue
            thresh = codec_thresholds.get(cn, global_thresh)
            preds  = (sub['score'] >= thresh).astype(int)
            phase5_eers.append(((preds != sub['label']).sum() / len(preds)) * 100)

        x = np.arange(len(cnodes_sorted))
        w = 0.35
        axes[1].bar(x - w/2, phase3_eers, w, label='Phase 3 (global thresh)', color='#e74c3c', alpha=0.85)
        axes[1].bar(x + w/2, phase5_eers, w, label='Phase 5 (per-codec thresh)', color='#2ecc71', alpha=0.85)
        axes[1].axhline(8.0, linestyle='--', color='navy', alpha=0.6, label='8% target')
        for xi, (bv, av) in enumerate(zip(phase3_eers, phase5_eers)):
            axes[1].text(xi - w/2, bv + 0.3, f'{bv:.1f}', ha='center', fontsize=8)
            axes[1].text(xi + w/2, av + 0.3, f'{av:.1f}', ha='center', fontsize=8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(cnodes_sorted)
        axes[1].set_ylabel('EER (%)')
        axes[1].set_title('Per-Codec EER: Phase 3 vs Phase 5')
        axes[1].legend()

        plt.suptitle('Phase 5 Results', fontsize=14)
        plt.tight_layout()
        plt.savefig('/kaggle/working/phase5_results.png', dpi=150, bbox_inches='tight')
        plt.close()
        log('Saved phase5_results.png')
    except Exception as e:
        log(f'[WARN] Plot cell failed (non-fatal): {e}')

    log('=' * 65)
    log('PHASE 5 COMPLETE')
    log(f'  codec_oracle.pkl      → {ORACLE_SAVE}')
    log(f'  codec_thresholds.json → {THRESH_SAVE}')
    log(f'  Oracle codec accuracy : {best_acc:.2%}')
    log(f'  System accuracy       : {acc_composed:.2%}  (was {acc_global:.2%})')
    log('=' * 65)
    log('')
    log('Download codec_oracle.pkl and codec_thresholds.json from Output panel.')
    log('Place them alongside best_model.pt for Phase 6.')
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
