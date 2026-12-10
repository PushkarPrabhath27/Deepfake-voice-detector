"""
Phase 7 Kaggle Notebook Generator — Final Evaluation + Groq Security Analyst
Performs comprehensive end-to-end evaluation of the full CIA-FG pipeline and
uses Groq Llama-3 to generate natural-language security analyst reports for
edge-case samples.

Outputs:
  - phase7_final_report.json
  - phase7_roc_curve.png
  - phase7_calibration.png
  - phase7_groq_report.txt   (if GROQ_API_KEY is set)

Run: python notebooks/gen_phase7_final_eval.py
"""
import json
import textwrap

OUT = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase7_final_eval.ipynb"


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
    # CIA-FG Phase 7: Final Evaluation + Groq Security Analyst
    ## Full end-to-end evaluation of the composed detection system

    **This notebook does three things:**

    1. **Final Evaluation**: Evaluate the complete pipeline
       (`best_model.pt` + `codec_oracle.pkl` + `codec_thresholds.json`)
       on the held-out **test set**, reporting EER, AUC, min-DCF, per-codec EER,
       and calibration error.

    2. **Latency Profiling**: Measure p50/p95/p99 inference latency.

    3. **Groq Security Analyst**: For the 10 most uncertain samples (highest variance
       between gate-weighted branch scores), call Groq Llama-3 to generate a
       plain-English "Security Analyst Report" explaining the decision factors.

    **Setup**:
    - Add `deepfake-phase1` dataset (spectrograms + manifests)
    - Add Phase 2 output containing `best_model.pt`
    - Add Phase 5 outputs: `codec_oracle.pkl`, `codec_thresholds.json`
    - Add a Kaggle secret called `GROQ_API_KEY` (for Groq integration; optional)
"""))

# ─── CELL 1: UNBUFFER ─────────────────────────────────────────────────────────
cells.append(code_cell("""
    import os, sys
    os.environ['PYTHONUNBUFFERED'] = '1'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print('KERNEL ALIVE — Phase 7 Final Evaluation + Groq Analyst', flush=True)
"""))

# ─── CELL 2: IMPORTS ─────────────────────────────────────────────────────────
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
    from sklearn.metrics import roc_curve, auc, brier_score_loss
    from sklearn.preprocessing import label_binarize
    from sklearn.calibration import calibration_curve

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    warnings.filterwarnings('ignore')

    N_TEST_SAMPLES  = 10_000    # subsample test set (use None for all)
    BATCH_SIZE      = 128
    N_GROQ_SAMPLES  = 10        # how many edge-case samples to explain with Groq

    def log(msg, t0=None):
        ts = datetime.datetime.now().strftime('%H:%M:%S')
        elapsed = f'  (+{time.time()-t0:.1f}s)' if t0 else ''
        print(f'[{ts}]{elapsed} {msg}', flush=True)

    DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    CODEC_MAP = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}
    log(f'Device: {DEVICE}')
"""))

# ─── CELL 3: AUTO-DISCOVERY ───────────────────────────────────────────────────
cells.append(code_cell("""
    DATA_ROOT, MODEL_PATH = None, None
    ORACLE_PATH, THRESH_PATH = None, None

    log('Scanning /kaggle/input...')
    for dirpath, _, filenames in os.walk('/kaggle/input'):
        if DATA_ROOT is None and 'test.json' in filenames and 'manifests' in dirpath:
            DATA_ROOT = dirpath.replace('/manifests', '')
            log(f'  Data root        : {DATA_ROOT}')
        if MODEL_PATH is None and 'best_model.pt' in filenames:
            MODEL_PATH = os.path.join(dirpath, 'best_model.pt')
            log(f'  Model            : {MODEL_PATH}')
        if ORACLE_PATH is None and 'codec_oracle.pkl' in filenames:
            ORACLE_PATH = os.path.join(dirpath, 'codec_oracle.pkl')
            log(f'  Codec oracle     : {ORACLE_PATH}')
        if THRESH_PATH is None and 'codec_thresholds.json' in filenames:
            THRESH_PATH = os.path.join(dirpath, 'codec_thresholds.json')
            log(f'  Codec thresholds : {THRESH_PATH}')

    if not all([DATA_ROOT, MODEL_PATH, ORACLE_PATH, THRESH_PATH]):
        for dp, _, fn in os.walk('/kaggle/input'):
            if fn: log(f'  {dp}: {fn[:5]}')
        raise FileNotFoundError('Missing inputs — check Kaggle dataset attachments.')

    # Load oracle + thresholds
    with open(ORACLE_PATH, 'rb') as f:
        oracle_bundle = pickle.load(f)
    oracle_clf    = oracle_bundle['model']
    oracle_scaler = oracle_bundle['scaler']

    with open(THRESH_PATH) as f:
        codec_thresholds = json.load(f)
    global_thresh = codec_thresholds.get('Unknown', 0.5)

    log(f'Oracle: {oracle_bundle["name"]}')
    log(f'Global threshold: {global_thresh:.4f}  (from Phase 5 calibration)')
    log('All resources loaded.')
"""))

# ─── CELL 4: MODEL ARCHITECTURE ──────────────────────────────────────────────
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

# ─── CELL 5: DATASET + HELPERS ────────────────────────────────────────────────
cells.append(code_cell("""
    def extract_oracle_features(mel):
        from scipy.stats import kurtosis, skew
        mel2d = mel[0] if mel.ndim == 3 else mel
        flat  = mel2d.ravel()
        return np.concatenate([
            mel2d.mean(axis=1), mel2d.std(axis=1),
            np.array([flat.mean(), flat.std(), float(skew(flat)), float(kurtosis(flat)),
                      float(np.percentile(flat, 10)), float(np.percentile(flat, 90))],
                     dtype='float32')
        ])


    def compute_eer(scores, labels):
        fpr, tpr, thrs = roc_curve(labels, scores)
        idx = np.nanargmin(np.abs(fpr - (1 - tpr)))
        return float(fpr[idx]) * 100, float(thrs[idx])


    def compute_min_dcf(scores, labels, p_target=0.05, c_fa=1.0, c_miss=1.0):
        fpr, tpr, _ = roc_curve(labels, scores)
        fnr = 1 - tpr
        dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
        return float(dcf.min())


    def compute_ece(probs, labels, n_bins=10):
        bins = np.linspace(0, 1, n_bins + 1)
        ece  = 0.0
        for i in range(n_bins):
            mask = (probs >= bins[i]) & (probs < bins[i+1])
            if mask.sum() == 0:
                continue
            acc  = labels[mask].mean()
            conf = probs[mask].mean()
            ece += mask.mean() * abs(acc - conf)
        return float(ece)


    class FinalTestDataset(Dataset):
        def __init__(self, manifest_path, root, max_samples=None):
            with open(manifest_path) as f:
                data = json.load(f)
            for d in data:
                d['spec_path'] = d['spec_path'].replace('/kaggle/working/', root + '/')
            if max_samples and len(data) > max_samples:
                rng  = np.random.default_rng(42)
                idxs = rng.choice(len(data), max_samples, replace=False)
                data = [data[i] for i in sorted(idxs)]
                log(f'  Subsampled to {len(data):,} test samples')
            self.data = data
            counts = dict(Counter(d['codec_label'] for d in self.data))
            log(f'  Test set: {len(self.data):,} samples | codec dist: {counts}')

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


    def collate_fn(batch):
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


    t0 = time.time()
    log('Loading test dataset...')
    test_ds = FinalTestDataset(f'{DATA_ROOT}/manifests/test.json', DATA_ROOT,
                               max_samples=N_TEST_SAMPLES)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=2,
                         pin_memory=True, collate_fn=collate_fn)
    log(f'Test loader ready: {len(test_ds):,} samples, {len(test_ld)} batches', t0)
"""))

# ─── CELL 6: FULL TEST EVALUATION ────────────────────────────────────────────
cells.append(code_cell("""
    t0 = time.time()
    log(f'Running full evaluation on test set — {len(test_ld)} batches (every 50 logged)...')

    all_records  = []
    latencies_ms = []
    n_batches    = len(test_ld)

    ORACLE_CONF_THRESHOLD = 0.60

    with torch.no_grad():
        for bi, batch in enumerate(test_ld):
            if batch is None:
                continue
            if bi % 50 == 0:
                log(f'  Batch {bi}/{n_batches}  ({100*bi/n_batches:.0f}%)  '
                    f'records={len(all_records):,}', t0)
            try:
                t_start = time.perf_counter()

                m   = batch['mel'].to(DEVICE).float()
                c   = batch['cqt'].to(DEVICE).float()
                p   = batch['phase'].to(DEVICE).float()
                out = detector(m, c, p)
                g   = out['gates']

                p_mel   = torch.sigmoid(out['mel']).squeeze(1)
                p_cqt   = torch.sigmoid(out['cqt']).squeeze(1)
                p_phase = torch.sigmoid(out['phase']).squeeze(1)
                scores  = (p_mel * g[:, 0] + p_cqt * g[:, 1] + p_phase * g[:, 2])

                # Oracle routing
                oracle_ft_np   = batch['oracle_ft'].numpy()
                oracle_ft_norm = oracle_scaler.transform(oracle_ft_np)
                oracle_preds   = oracle_clf.predict(oracle_ft_norm)
                oracle_confs   = oracle_clf.predict_proba(oracle_ft_norm).max(axis=1)

                t_end = time.perf_counter()
                ms_per_sample = (t_end - t_start) * 1000 / len(scores)
                latencies_ms.extend([ms_per_sample] * len(scores))

                for j in range(len(scores)):
                    sc = scores[j].item()
                    if not np.isfinite(sc):
                        continue
                    codec_name = CODEC_MAP.get(int(oracle_preds[j]), 'Unknown')
                    oracle_conf = float(oracle_confs[j])
                    if oracle_conf >= ORACLE_CONF_THRESHOLD:
                        thresh = codec_thresholds.get(codec_name, global_thresh)
                    else:
                        thresh = global_thresh

                    all_records.append({
                        'score':       sc,
                        'label':       int(batch['label'][j].item()),
                        'codec':       CODEC_MAP.get(int(batch['codec'][j].item()), 'Unknown'),
                        'oracle_codec': codec_name,
                        'oracle_conf': oracle_conf,
                        'thresh':      thresh,
                        'p_mel':       float(p_mel[j].item()),
                        'p_cqt':       float(p_cqt[j].item()),
                        'p_phase':     float(p_phase[j].item()),
                        'g_mel':       float(g[j, 0].item()),
                        'g_cqt':       float(g[j, 1].item()),
                        'g_phase':     float(g[j, 2].item()),
                        'branch_var':  float(np.var([float(p_mel[j]), float(p_cqt[j]), float(p_phase[j])])),
                    })
                del m, c, p
            except Exception as ex:
                log(f'  [WARN] Batch {bi}: {ex}')
                continue
            if bi % 100 == 0:
                gc.collect()
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()

    log(f'Evaluation complete — {len(all_records):,} records', t0)
    df = pd.DataFrame(all_records)

    # ── Global metrics ────────────────────────────────────────────────────────
    global_eer,  global_thresh_eer  = compute_eer(df['score'], df['label'])
    global_auc   = float(auc(*roc_curve(df['label'], df['score'])[:2]))
    global_dcf   = compute_min_dcf(df['score'].values, df['label'].values)
    global_ece   = compute_ece(df['score'].values, df['label'].values)
    global_brier = float(brier_score_loss(df['label'], df['score']))

    lat = np.array(latencies_ms)
    log('')
    log('=' * 65)
    log('PHASE 7 GLOBAL METRICS (composed system on test set)')
    log(f'  EER        : {global_eer:.2f}%  (thresh={global_thresh_eer:.4f})')
    log(f'  AUC        : {global_auc:.4f}')
    log(f'  min-DCF    : {global_dcf:.4f}')
    log(f'  ECE        : {global_ece:.4f}')
    log(f'  Brier Score: {global_brier:.4f}')
    log(f'  Latency    : p50={np.percentile(lat,50):.1f}ms  p95={np.percentile(lat,95):.1f}ms  p99={np.percentile(lat,99):.1f}ms')
    log('=' * 65)
"""))

# ─── CELL 7: PER-CODEC METRICS ────────────────────────────────────────────────
cells.append(code_cell("""
    # Phase 3 baselines for comparison
    PHASE3_EER = {'G711a': 4.11, 'AMR-NB': 18.43, 'G711u': 19.47,
                  'Opus': 16.12, 'GSM-FR': 0.00}

    per_codec_results = {}
    log('Per-codec breakdown:')
    log(f'  {"Codec":8s}  {"Phase7 EER":>10s}  {"Phase3 EER":>10s}  {"Delta":>8s}  {"AUC":>8s}  {"N":>6s}')
    log(f'  {"-"*8}  {"-"*10}  {"-"*10}  {"-"*8}  {"-"*8}  {"-"*6}')

    for codec in sorted(df['codec'].unique()):
        sub = df[df['codec'] == codec]
        if sub['label'].nunique() < 2 or len(sub) < 20:
            continue
        eer_c, _    = compute_eer(sub['score'], sub['label'])
        auc_c       = float(auc(*roc_curve(sub['label'], sub['score'])[:2]))
        dcf_c       = compute_min_dcf(sub['score'].values, sub['label'].values)
        p3          = PHASE3_EER.get(codec, 0.0)
        delta       = eer_c - p3
        per_codec_results[codec] = {
            'EER':       eer_c,
            'AUC':       auc_c,
            'min_DCF':   dcf_c,
            'phase3_EER': p3,
            'delta':     delta,
            'n':         int(len(sub)),
        }
        log(f'  {codec:8s}  {eer_c:>10.2f}%  {p3:>10.2f}%  {delta:>+7.2f}%  {auc_c:>8.4f}  {len(sub):>6,}')

    lat_arr = np.array(latencies_ms)
    final_report = {
        'global': {
            'EER':        global_eer,
            'AUC':        global_auc,
            'min_DCF':    global_dcf,
            'ECE':        global_ece,
            'Brier':      global_brier,
        },
        'per_codec': per_codec_results,
        'latency_ms': {
            'mean':  float(lat_arr.mean()),
            'p50':   float(np.percentile(lat_arr, 50)),
            'p95':   float(np.percentile(lat_arr, 95)),
            'p99':   float(np.percentile(lat_arr, 99)),
        },
        'n_samples': len(df),
        'timestamp': datetime.datetime.now().isoformat(),
    }

    REPORT_PATH = '/kaggle/working/phase7_final_report.json'
    with open(REPORT_PATH, 'w') as f:
        json.dump(final_report, f, indent=2)
    log(f'Final report saved → {REPORT_PATH}')
"""))

# ─── CELL 8: ROC CURVE + CALIBRATION PLOT ─────────────────────────────────────
cells.append(code_cell("""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # ── ROC Curve (global + per-codec) ──────────────────────────────────────
        fpr_g, tpr_g, _ = roc_curve(df['label'], df['score'])
        axes[0].plot(fpr_g, tpr_g, linewidth=2.5, color='#2c3e50',
                     label=f'Global AUC={global_auc:.4f}', zorder=5)
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        for i, codec in enumerate(sorted(df['codec'].unique())):
            sub = df[df['codec'] == codec]
            if sub['label'].nunique() < 2:
                continue
            fpr_c, tpr_c, _ = roc_curve(sub['label'], sub['score'])
            auc_c = float(auc(fpr_c, tpr_c))
            axes[0].plot(fpr_c, tpr_c, linewidth=1.5, linestyle='--',
                         color=colors[i % len(colors)],
                         label=f'{codec} AUC={auc_c:.4f}', alpha=0.8)
        axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curves — Phase 7 Test Set')
        axes[0].legend(fontsize=8, loc='lower right')
        axes[0].grid(alpha=0.3)

        # ── Calibration Curve ────────────────────────────────────────────────────
        fraction_pos, mean_pred = calibration_curve(df['label'], df['score'], n_bins=10)
        axes[1].plot(mean_pred, fraction_pos, 's-', linewidth=2, color='#e74c3c',
                     label=f'CIA-FG  ECE={global_ece:.4f}')
        axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
        axes[1].fill_between(mean_pred, fraction_pos, mean_pred,
                             alpha=0.1, color='#e74c3c', label='Calibration gap')
        axes[1].set_xlabel('Mean Predicted Probability')
        axes[1].set_ylabel('Fraction of Positives (True Spoof Rate)')
        axes[1].set_title(f'Calibration Reliability Diagram\\nECE={global_ece:.4f}  |  Brier={global_brier:.4f}')
        axes[1].legend(fontsize=9)
        axes[1].grid(alpha=0.3)

        plt.suptitle('Phase 7: CIA-FG Final Evaluation Results', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('/kaggle/working/phase7_roc_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
        log('Saved phase7_roc_curve.png')
    except Exception as e:
        log(f'[WARN] ROC/calibration plot failed (non-fatal): {e}')
"""))

# ─── CELL 9: GROQ SECURITY ANALYST ────────────────────────────────────────────
cells.append(code_cell("""
    # ─── Groq Security Analyst ─────────────────────────────────────────────────
    # This cell uses the Groq API to generate plain-English security analyst
    # reports for the N_GROQ_SAMPLES most uncertain predictions.
    # Uncertainty = high variance across branch scores (mel vs cqt vs phase disagree).

    GROQ_API_KEY = os.environ.get('GROQ_API_KEY', '')

    if not GROQ_API_KEY:
        # Try Kaggle secrets
        try:
            from kaggle_secrets import UserSecretsClient
            GROQ_API_KEY = UserSecretsClient().get_secret('GROQ_API_KEY')
            log('Groq API key loaded from Kaggle secrets.')
        except Exception:
            log('[INFO] No GROQ_API_KEY found — skipping Groq analyst cell.')
            log('       To enable: add a Kaggle secret named GROQ_API_KEY')
            GROQ_API_KEY = ''

    if GROQ_API_KEY:
        try:
            import subprocess, sys
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'groq'])
            from groq import Groq

            client = Groq(api_key=GROQ_API_KEY)

            # Select the most uncertain samples (highest branch variance) from BOTH classes
            df_sorted = df.nlargest(N_GROQ_SAMPLES * 2, 'branch_var')
            # Balance real/fake
            uncertain_real = df_sorted[df_sorted['label'] == 0].head(N_GROQ_SAMPLES // 2)
            uncertain_fake = df_sorted[df_sorted['label'] == 1].head(N_GROQ_SAMPLES // 2)
            edge_cases = pd.concat([uncertain_real, uncertain_fake]).head(N_GROQ_SAMPLES)

            log(f'Selected {len(edge_cases)} edge-case samples for Groq analysis')
            log(f'  {(edge_cases["label"]==1).sum()} fake, {(edge_cases["label"]==0).sum()} real')
            log('')

            groq_reports = []

            def _make_prompt(row):
                true_label_str = 'GENUINE (real human voice)' if row['label'] == 0 else 'DEEPFAKE (AI-synthesized)'
                decision       = 'SPOOF DETECTED' if row['score'] >= row['thresh'] else 'BONAFIDE (REAL)'
                correct        = 'CORRECT' if (row['score'] >= row['thresh']) == row['label'] else 'WRONG'
                template = (
                    "You are a senior voice authentication security analyst at a call center.\\n"
                    "You are reviewing an AI-based deepfake voice detection decision.\\n\\n"
                    "CASE DETAILS:\\n"
                    "- Detection Score:    {score}  (threshold: {thresh})\\n"
                    "- System Decision:    {decision}  [{correct}]\\n"
                    "- Ground Truth:       {true_label}\\n"
                    "- Codec Detected:     {codec}  (oracle confidence: {oracle_conf})\\n\\n"
                    "BRANCH ANALYSIS:\\n"
                    "- Mel branch:        score={p_mel}  gate_weight={g_mel}\\n"
                    "- CQT branch:        score={p_cqt}  gate_weight={g_cqt}\\n"
                    "- Phase branch:      score={p_phase}  gate_weight={g_phase}\\n"
                    "- Branch variance:   {branch_var}  (HIGH — branches disagree)\\n\\n"
                    "CODEC CONTEXT:\\n"
                    "- G711u/G711a (PCM companding): Mel branch most reliable\\n"
                    "- AMR-NB/GSM-FR (parametric):   CQT branch most reliable\\n"
                    "- Opus (hybrid SILK+CELT):       Phase branch most reliable\\n\\n"
                    "Write a concise 3-4 sentence security analyst report explaining:\\n"
                    "1. Why the branches disagree on this sample\\n"
                    "2. What the codec detection tells us about which branch to trust\\n"
                    "3. Whether the system made the right call and what risk this poses\\n"
                    "4. One specific recommendation for a human reviewer\\n\\n"
                    "Keep it professional, crisp, and under 120 words."
                )
                return template.format(
                    score=f"{row['score']:.4f}",
                    thresh=f"{row['thresh']:.4f}",
                    decision=decision, correct=correct,
                    true_label=true_label_str,
                    codec=row['oracle_codec'],
                    oracle_conf=f"{row['oracle_conf']:.0%}",
                    p_mel=f"{row['p_mel']:.4f}", g_mel=f"{row['g_mel']:.3f}",
                    p_cqt=f"{row['p_cqt']:.4f}", g_cqt=f"{row['g_cqt']:.3f}",
                    p_phase=f"{row['p_phase']:.4f}", g_phase=f"{row['g_phase']:.3f}",
                    branch_var=f"{row['branch_var']:.6f}",
                )

            for i, (_, row) in enumerate(edge_cases.iterrows()):
                log(f'  Groq analysis {i+1}/{len(edge_cases)}: score={row["score"]:.4f}  label={int(row["label"])}  codec={row["oracle_codec"]}')
                try:
                    resp = client.chat.completions.create(
                        model='llama-3.3-70b-versatile',
                        messages=[{'role': 'user', 'content': _make_prompt(row)}],
                        max_tokens=200,
                        temperature=0.3,
                    )
                    analysis = resp.choices[0].message.content.strip()
                except Exception as ex:
                    analysis = f'[Groq API error: {ex}]'

                report_entry = {
                    'sample_id':      i + 1,
                    'score':          round(row['score'], 4),
                    'threshold':      round(row['thresh'], 4),
                    'true_label':     int(row['label']),
                    'decision':       'FAKE' if row['score'] >= row['thresh'] else 'REAL',
                    'correct':        (row['score'] >= row['thresh']) == row['label'],
                    'codec_detected': row['oracle_codec'],
                    'branch_variance': round(row['branch_var'], 6),
                    'groq_analysis':  analysis,
                }
                groq_reports.append(report_entry)

                print(f'\\n──── Sample {i+1} ────────────────────────────────────────────')
                print(f'Score={row["score"]:.4f}  True label={"FAKE" if row["label"] else "REAL"}  '
                      f'Decision={"FAKE" if row["score"] >= row["thresh"] else "REAL"}  '
                      f'Correct={report_entry["correct"]}')
                print(f'Codec: {row["oracle_codec"]}  Branch var: {row["branch_var"]:.6f}')
                print(f'\\nGroq Security Analyst Report:\\n{analysis}\\n', flush=True)

            # Save Groq reports
            GROQ_REPORT_PATH = '/kaggle/working/phase7_groq_report.json'
            with open(GROQ_REPORT_PATH, 'w') as f:
                json.dump(groq_reports, f, indent=2)
            log(f'Groq reports saved → {GROQ_REPORT_PATH}')

        except Exception as e:
            log(f'[ERROR] Groq integration failed: {e}')
            import traceback; traceback.print_exc()
    else:
        log('Groq integration skipped (no API key).')
"""))

# ─── CELL 10: FINAL SUMMARY ───────────────────────────────────────────────────
cells.append(code_cell("""
    log('=' * 65)
    log('PHASE 7 COMPLETE — FINAL SUMMARY')
    log('')
    log('GLOBAL PERFORMANCE:')
    log(f'  EER     : {global_eer:.2f}%   (target: ≤8%)')
    log(f'  AUC     : {global_auc:.4f}')
    log(f'  min-DCF : {global_dcf:.4f}')
    log(f'  ECE     : {global_ece:.4f}  (lower = better calibration)')
    log('')
    log('PER-CODEC EER vs PHASE 3:')
    for codec, v in per_codec_results.items():
        arrow = '▼' if v['delta'] < 0 else '▲'
        log(f'  {codec:8s}: {v["EER"]:.2f}%  {arrow}  Phase3={v["phase3_EER"]:.2f}%')
    log('')
    log(f'LATENCY: p50={final_report["latency_ms"]["p50"]:.1f}ms  '
        f'p95={final_report["latency_ms"]["p95"]:.1f}ms')
    log('')
    log('OUTPUT FILES:')
    log(f'  phase7_final_report.json')
    log(f'  phase7_roc_curve.png')
    if 'GROQ_API_KEY' in dir() and GROQ_API_KEY:
        log(f'  phase7_groq_report.json')
    log('')
    log('Download all files from the Output panel.')
    log('=' * 65)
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
