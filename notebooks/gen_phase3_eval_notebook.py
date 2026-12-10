import json, os

NOTEBOOK_PATH = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase3_evaluation.ipynb"

# ============================================================================
# PHASE 3: DEEP EVALUATION & ANALYSIS NOTEBOOK GENERATOR
# ----------------------------------------------------------------------------
# BULLETPROOF DESIGN:
#   - Auto-discovers ALL paths (data root + model) by filesystem walk
#   - No hardcoded usernames or dataset names required
#   - flush=True on every print for real-time Kaggle log visibility
#   - try/except around every analysis block — one failed plot won't crash all
#   - Full-precision evaluation (no autocast) to prevent NaN outputs
#   - Safe collate to skip corrupt files
# ============================================================================

cells = []

# --------------- MD HEADER ---------------
cells.append({"cell_type":"markdown","metadata":{},"source":[
    "# DeepFake Voice Detector — Phase 3: Deep Evaluation & Analysis\n",
    "## CIA-FG System | Threshold Tuning · Per-Codec Stratification · Gating Analysis\n\n",
    "### Before Running:\n",
    "1. In the **right-side panel → Data**, click **+ Add Data**.\n",
    "2. Click the **Notebook Output Files** tab.\n",
    "3. Search for your own training notebook (e.g. `notebookc16131e3c6`).\n",
    "4. Click **Add**. You will now see `best_model.pt` in your input files.\n",
    "5. The `deepfake-phase1` dataset should already be attached.\n",
    "6. Run All ▶"
]})

# --------------- CELL 1: UNBUFFER ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "import os, sys\n",
    "os.environ['PYTHONUNBUFFERED'] = '1'\n",
    "try: sys.stdout.reconfigure(line_buffering=True)\n",
    "except: pass\n",
    "print('KERNEL ALIVE — Phase 3 Evaluation', flush=True)\n"
]})

# --------------- CELL 2: IMPORTS & LOG HELPER ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "import json, time, datetime, warnings\n",
    "from pathlib import Path\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.nn.functional as F\n",
    "from torch.utils.data import Dataset, DataLoader\n",
    "from sklearn.metrics import roc_curve, auc, confusion_matrix\n",
    "import matplotlib.pyplot as plt\n",
    "import matplotlib.patches as mpatches\n",
    "import seaborn as sns\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "def log(msg): print(f'[{datetime.datetime.now().strftime(\"%H:%M:%S\")}] {msg}', flush=True)\n",
    "\n",
    "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "log(f'Device: {DEVICE} | PyTorch: {torch.__version__}')\n"
]})

# --------------- CELL 3: AUTO-DISCOVERY ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "# === AUTO PATH DISCOVERY ===\n",
    "# Walks /kaggle/input for data and model — no hardcoded names needed\n",
    "DATA_ROOT = None\n",
    "MODEL_PATH = None\n",
    "\n",
    "log('Scanning /kaggle/input...')\n",
    "for root, dirs, files in os.walk('/kaggle/input'):\n",
    "    if DATA_ROOT is None and 'val.json' in files and 'manifests' in root:\n",
    "        DATA_ROOT = root.replace('/manifests', '')\n",
    "        log(f'  Data Root: {DATA_ROOT}')\n",
    "    if MODEL_PATH is None and 'best_model.pt' in files:\n",
    "        MODEL_PATH = os.path.join(root, 'best_model.pt')\n",
    "        log(f'  Model: {MODEL_PATH}')\n",
    "    if DATA_ROOT and MODEL_PATH:\n",
    "        break\n",
    "\n",
    "# Fallback: list all input dirs to help user diagnose\n",
    "if not DATA_ROOT or not MODEL_PATH:\n",
    "    log('ERROR — Could not find all required files. Listing /kaggle/input:')\n",
    "    for r, d, f in os.walk('/kaggle/input'):\n",
    "        if f: log(f'  {r}: {f[:5]}')\n",
    "    if not DATA_ROOT: raise FileNotFoundError('deepfake-phase1 data not found')\n",
    "    if not MODEL_PATH: raise FileNotFoundError('best_model.pt not found. Attach your Phase 2 notebook output.')\n",
    "\n",
    "log('All resources located.')\n",
    "log(f'Model size: {os.path.getsize(MODEL_PATH)/1e6:.1f} MB')\n"
]})

# --------------- CELL 4: MODEL ARCHITECTURE ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "# === CIA-FG ARCHITECTURE (must match Phase 2 exactly) ===\n",
    "class TransformerBranch(nn.Module):\n",
    "    def __init__(self, in_ch, freq_bins, d=256):\n",
    "        super().__init__()\n",
    "        self.proj = nn.Linear(freq_bins * in_ch, d)\n",
    "        self.pos = nn.Parameter(torch.randn(1, 201, d) * 0.02)\n",
    "        layer = nn.TransformerEncoderLayer(d, 8, d*4, 0.1, batch_first=True, activation='gelu')\n",
    "        self.tf = nn.TransformerEncoder(layer, 4)\n",
    "        self.clf = nn.Linear(d, 1)\n",
    "    def forward(self, x, feat=False):\n",
    "        B, C, F, T = x.shape\n",
    "        x = self.proj(x.permute(0,3,1,2).reshape(B,T,-1)) + self.pos\n",
    "        x = self.tf(x).mean(dim=1)\n",
    "        return x if feat else self.clf(x)\n",
    "\n",
    "class DeepFakeDetector(nn.Module):\n",
    "    def __init__(self):\n",
    "        super().__init__()\n",
    "        self.mel_b = TransformerBranch(1, 128)\n",
    "        self.cqt_b = TransformerBranch(1, 84)\n",
    "        self.pha_b = TransformerBranch(2, 257)\n",
    "        self.codec_clf = nn.Linear(768, 5)\n",
    "        self.gating = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3), nn.Softmax(dim=-1))\n",
    "    def forward(self, m, c, p):\n",
    "        fm, fc, fp = self.mel_b(m, True), self.cqt_b(c, True), self.pha_b(p, True)\n",
    "        pooled = torch.cat([fm, fc, fp], -1)\n",
    "        codec = self.codec_clf(pooled)\n",
    "        gate = self.gating(F.softmax(codec, -1))\n",
    "        return {'mel': self.mel_b.clf(fm), 'cqt': self.cqt_b.clf(fc),\n",
    "                'phase': self.pha_b.clf(fp), 'codec': codec, 'gates': gate}\n",
    "\n",
    "log('Architecture defined.')\n"
]})

# --------------- CELL 5: DATASET ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "CODEC_NAMES = {0: 'G711u', 1: 'G711a', 2: 'AMR-NB', 3: 'Opus', 4: 'GSM-FR'}\n",
    "\n",
    "def safe_collate(batch):\n",
    "    batch = [b for b in batch if b is not None]\n",
    "    if not batch: return None\n",
    "    return {\n",
    "        'mel':   torch.stack([torch.tensor(b['mel']) for b in batch]),\n",
    "        'cqt':   torch.stack([torch.tensor(b['cqt']) for b in batch]),\n",
    "        'phase': torch.stack([torch.tensor(b['phase']) for b in batch]),\n",
    "        'label': torch.LongTensor([b['label'] for b in batch]),\n",
    "        'codec': [b['codec'] for b in batch],\n",
    "    }\n",
    "\n",
    "class EvalDataset(Dataset):\n",
    "    def __init__(self, manifest_path, root):\n",
    "        log(f'  Loading {Path(manifest_path).name}...')\n",
    "        with open(manifest_path) as f: self.data = json.load(f)\n",
    "        self.root = root\n",
    "        for d in self.data:\n",
    "            d['spec_path'] = d['spec_path'].replace('/kaggle/working/', self.root + '/')\n",
    "        log(f'  {len(self.data):,} samples')\n",
    "    def __len__(self): return len(self.data)\n",
    "    def __getitem__(self, idx):\n",
    "        item = self.data[idx]\n",
    "        try:\n",
    "            with np.load(item['spec_path']) as f:\n",
    "                mel = f['mel'].astype('float32')\n",
    "                cqt = f['cqt'].astype('float32')\n",
    "                ph  = f['phase'].astype('float32')\n",
    "            if not (np.isfinite(mel).all() and np.isfinite(cqt).all() and np.isfinite(ph).all()):\n",
    "                return None\n",
    "            codec_name = CODEC_NAMES.get(item['codec_label'], 'Unknown')\n",
    "            return {'mel': mel, 'cqt': cqt, 'phase': ph,\n",
    "                    'label': item['label'], 'codec': codec_name}\n",
    "        except: return None\n",
    "\n",
    "log('Loading val dataset...')\n",
    "val_ds = EvalDataset(f'{DATA_ROOT}/manifests/val.json', DATA_ROOT)\n",
    "val_ld = DataLoader(val_ds, batch_size=128, num_workers=2,\n",
    "                    pin_memory=True, collate_fn=safe_collate)\n",
    "log(f'Val loader ready: {len(val_ds):,} samples')\n"
]})

# --------------- CELL 6: LOAD MODEL & RUN INFERENCE ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "log('Loading model weights...')\n",
    "model = DeepFakeDetector().to(DEVICE)\n",
    "model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))\n",
    "model.eval()\n",
    "log(f'Model loaded: {sum(p.numel() for p in model.parameters()):,} params')\n",
    "\n",
    "log('Running full-precision inference (no autocast — prevents NaN)...')\n",
    "results = []\n",
    "t0 = time.time()\n",
    "with torch.no_grad():\n",
    "    for i, batch in enumerate(val_ld):\n",
    "        if batch is None: continue\n",
    "        try:\n",
    "            m = batch['mel'].to(DEVICE).float()\n",
    "            c = batch['cqt'].to(DEVICE).float()\n",
    "            p = batch['phase'].to(DEVICE).float()\n",
    "            out = model(m, c, p)\n",
    "\n",
    "            p_m = torch.sigmoid(out['mel'])\n",
    "            p_c = torch.sigmoid(out['cqt'])\n",
    "            p_p = torch.sigmoid(out['phase'])\n",
    "            g = out['gates']\n",
    "            # Gated fusion\n",
    "            prob = (p_m * g[:,0:1] + p_c * g[:,1:2] + p_p * g[:,2:3]).squeeze(1)\n",
    "\n",
    "            for j in range(len(prob)):\n",
    "                results.append({\n",
    "                    'prob':      prob[j].item(),\n",
    "                    'prob_mel':  p_m[j].item(),\n",
    "                    'prob_cqt':  p_c[j].item(),\n",
    "                    'prob_pha':  p_p[j].item(),\n",
    "                    'label':     batch['label'][j].item(),\n",
    "                    'codec':     batch['codec'][j],\n",
    "                    'gate_mel':  g[j, 0].item(),\n",
    "                    'gate_cqt':  g[j, 1].item(),\n",
    "                    'gate_pha':  g[j, 2].item(),\n",
    "                })\n",
    "            if i % 20 == 0:\n",
    "                log(f'  Batch {i}/{len(val_ld)} | Samples so far: {len(results):,}')\n",
    "        except Exception as e:\n",
    "            log(f'  [WARN] Batch {i} skipped: {e}')\n",
    "            continue\n",
    "\n",
    "df = pd.DataFrame(results)\n",
    "# Remove any NaN predictions before analysis\n",
    "df = df[np.isfinite(df['prob'])].reset_index(drop=True)\n",
    "dt = time.time() - t0\n",
    "log(f'Inference complete: {len(df):,} valid samples in {dt:.1f}s')\n"
]})

# --------------- CELL 7: OVERALL ROC & EER ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    fpr, tpr, thresholds = roc_curve(df['label'], df['prob'])\n",
    "    fnr = 1 - tpr\n",
    "    eer_idx = np.nanargmin(np.abs(fpr - fnr))\n",
    "    eer = float(fpr[eer_idx])\n",
    "    roc_auc = auc(fpr, tpr)\n",
    "    opt_thresh = float(thresholds[eer_idx])\n",
    "\n",
    "    log('')\n",
    "    log('============================================================')\n",
    "    log(f'OVERALL EER          : {eer:.4f}  ({eer*100:.2f}%)')\n",
    "    log(f'AUC                  : {roc_auc:.4f}')\n",
    "    log(f'Optimal Threshold    : {opt_thresh:.4f}')\n",
    "    log('============================================================')\n",
    "\n",
    "    plt.figure(figsize=(8, 6))\n",
    "    plt.plot(fpr, tpr, color='royalblue', lw=2, label=f'ROC (AUC = {roc_auc:.4f})')\n",
    "    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)\n",
    "    plt.scatter([fpr[eer_idx]], [tpr[eer_idx]], color='red', s=100,\n",
    "                zorder=5, label=f'EER = {eer*100:.2f}%  (thresh={opt_thresh:.2f})')\n",
    "    plt.xlabel('False Positive Rate (False Alarm)', fontsize=13)\n",
    "    plt.ylabel('True Positive Rate (Detection)', fontsize=13)\n",
    "    plt.title('ROC Curve — CIA-FG DeepFake Detector', fontsize=15)\n",
    "    plt.legend(fontsize=12)\n",
    "    plt.grid(alpha=0.3)\n",
    "    plt.tight_layout()\n",
    "    plt.savefig('/kaggle/working/roc_curve.png', dpi=150)\n",
    "    plt.show()\n",
    "    log('ROC plot saved.')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] ROC analysis failed: {e}')\n"
]})

# --------------- CELL 8: THRESHOLD TUNING TABLE ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    log('')\n",
    "    log('--- THRESHOLD TUNING GUIDE ---')\n",
    "    log(f'{\"Threshold\":>12} | {\"False Alarm\":>12} | {\"Missed Detect\":>14} | Recommendation')\n",
    "    log('-' * 65)\n",
    "    for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:\n",
    "        y_pred = (df['prob'] >= t).astype(int)\n",
    "        cm = confusion_matrix(df['label'], y_pred)\n",
    "        if cm.shape == (2, 2):\n",
    "            tn, fp, fn, tp = cm.ravel()\n",
    "            far = fp / max(fp + tn, 1)\n",
    "            frr = fn / max(fn + tp, 1)\n",
    "            note = ''\n",
    "            if abs(t - opt_thresh) < 0.05: note = '◀ OPTIMAL'\n",
    "            if t == 0.50: note = '< standard'\n",
    "            log(f'{t:>12.2f} | {far:>11.2%}  | {frr:>13.2%}  | {note}')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] Threshold table failed: {e}')\n"
]})

# --------------- CELL 9: PER-CODEC STRATIFICATION ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    log('')\n",
    "    log('--- PER-CODEC EER STRATIFICATION ---')\n",
    "    log(f'{\"Codec\":>10} | {\"N\":>7} | {\"EER\":>8} | {\"Gate_Mel\":>9} | {\"Gate_CQT\":>9} | {\"Gate_Ph\":>8}')\n",
    "    log('-' * 65)\n",
    "\n",
    "    codec_stats = []\n",
    "    for codec in sorted(df['codec'].unique()):\n",
    "        sub = df[df['codec'] == codec]\n",
    "        if sub['label'].nunique() < 2:\n",
    "            log(f'  [SKIP] {codec}: only one class present')\n",
    "            continue\n",
    "        f2, t2, _ = roc_curve(sub['label'], sub['prob'])\n",
    "        eer_c = float(f2[np.nanargmin(np.abs(f2 - (1-t2)))])\n",
    "        gm = sub['gate_mel'].mean()\n",
    "        gc = sub['gate_cqt'].mean()\n",
    "        gp = sub['gate_pha'].mean()\n",
    "        codec_stats.append({'Codec': codec, 'N': len(sub), 'EER': eer_c, 'Mel': gm, 'CQT': gc, 'Phase': gp})\n",
    "        log(f'{codec:>10} | {len(sub):>7,} | {eer_c:>7.2%} | {gm:>9.3f} | {gc:>9.3f} | {gp:>8.3f}')\n",
    "\n",
    "    strat_df = pd.DataFrame(codec_stats).sort_values('EER')\n",
    "\n",
    "    fig, ax = plt.subplots(figsize=(10, 5))\n",
    "    colors = ['green' if r['EER'] < 0.08 else 'orange' if r['EER'] < 0.12 else 'red'\n",
    "              for _, r in strat_df.iterrows()]\n",
    "    bars = ax.bar(strat_df['Codec'], strat_df['EER'] * 100, color=colors)\n",
    "    ax.axhline(eer * 100, linestyle='--', color='navy', label=f'Overall EER: {eer*100:.2f}%')\n",
    "    ax.set_ylabel('Equal Error Rate (%)', fontsize=13)\n",
    "    ax.set_title('Per-Codec EER Breakdown — CIA-FG Detector', fontsize=14)\n",
    "    patches = [mpatches.Patch(color='green', label='< 8% (Excellent)'),\n",
    "               mpatches.Patch(color='orange', label='8-12% (Acceptable)'),\n",
    "               mpatches.Patch(color='red', label='> 12% (Needs Work)')]\n",
    "    ax.legend(handles=patches + [plt.Line2D([0],[0], linestyle='--', color='navy', label=f'Overall: {eer*100:.2f}%')], fontsize=11)\n",
    "    ax.set_xlabel('Codec', fontsize=13)\n",
    "    plt.tight_layout()\n",
    "    plt.savefig('/kaggle/working/codec_eer.png', dpi=150)\n",
    "    plt.show()\n",
    "    log('Codec EER plot saved.')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] Codec stratification failed: {e}')\n"
]})

# --------------- CELL 10: GATING ANALYSIS ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    log('')\n",
    "    log('--- GATING MATRIX HEATMAP ---')\n",
    "    gate_matrix = strat_df.set_index('Codec')[['Mel', 'CQT', 'Phase']]\n",
    "\n",
    "    fig, ax = plt.subplots(figsize=(8, 5))\n",
    "    sns.heatmap(gate_matrix, annot=True, fmt='.3f', cmap='YlOrRd', ax=ax,\n",
    "                linewidths=0.5, cbar_kws={'label': 'Average Gate Weight'})\n",
    "    ax.set_title('Learned Gating Network — Codec vs Feature Branch Weights', fontsize=14)\n",
    "    ax.set_ylabel('Codec', fontsize=12)\n",
    "    ax.set_xlabel('Feature Branch', fontsize=12)\n",
    "    plt.tight_layout()\n",
    "    plt.savefig('/kaggle/working/gating_heatmap.png', dpi=150)\n",
    "    plt.show()\n",
    "    log('Gating heatmap saved.')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] Gating analysis failed: {e}')\n"
]})

# --------------- CELL 11: CONFUSION MATRIX ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    log('')\n",
    "    log(f'--- CONFUSION MATRIX (threshold={opt_thresh:.4f}) ---')\n",
    "    y_pred = (df['prob'] >= opt_thresh).astype(int)\n",
    "    cm = confusion_matrix(df['label'], y_pred)\n",
    "    tn, fp, fn, tp = cm.ravel()\n",
    "\n",
    "    log(f'  True Positives  (Fake correctly caught): {tp:>6,}')\n",
    "    log(f'  True Negatives  (Real correctly passed): {tn:>6,}')\n",
    "    log(f'  False Positives (Real flagged as Fake): {fp:>6,}')\n",
    "    log(f'  False Negatives (Fake that slipped by): {fn:>6,}')\n",
    "    log(f'  Accuracy: {(tp+tn)/(tp+tn+fp+fn)*100:.2f}%')\n",
    "\n",
    "    fig, ax = plt.subplots(figsize=(6, 5))\n",
    "    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,\n",
    "                xticklabels=['Pred: Real', 'Pred: Fake'],\n",
    "                yticklabels=['True: Real', 'True: Fake'])\n",
    "    ax.set_title(f'Confusion Matrix (Threshold = {opt_thresh:.2f})', fontsize=13)\n",
    "    plt.tight_layout()\n",
    "    plt.savefig('/kaggle/working/confusion_matrix.png', dpi=150)\n",
    "    plt.show()\n",
    "    log('Confusion matrix saved.')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] Confusion matrix failed: {e}')\n"
]})

# --------------- CELL 12: SCORE DISTRIBUTION ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "try:\n",
    "    log('')\n",
    "    log('--- SCORE DISTRIBUTION PLOT ---')\n",
    "    real_scores = df[df['label'] == 0]['prob']\n",
    "    fake_scores = df[df['label'] == 1]['prob']\n",
    "\n",
    "    fig, ax = plt.subplots(figsize=(10, 5))\n",
    "    ax.hist(real_scores, bins=80, alpha=0.6, color='steelblue', density=True, label=f'Real ({len(real_scores):,})')\n",
    "    ax.hist(fake_scores, bins=80, alpha=0.6, color='tomato', density=True, label=f'Fake ({len(fake_scores):,})')\n",
    "    ax.axvline(opt_thresh, color='black', linestyle='--', linewidth=2, label=f'Optimal Threshold = {opt_thresh:.2f}')\n",
    "    ax.set_xlabel('Predicted \"Fake\" Probability Score', fontsize=13)\n",
    "    ax.set_ylabel('Density', fontsize=13)\n",
    "    ax.set_title('Score Distribution: Real vs Fake', fontsize=14)\n",
    "    ax.legend(fontsize=12)\n",
    "    ax.grid(alpha=0.3)\n",
    "    plt.tight_layout()\n",
    "    plt.savefig('/kaggle/working/score_distribution.png', dpi=150)\n",
    "    plt.show()\n",
    "    log('Score distribution saved.')\n",
    "except Exception as e:\n",
    "    log(f'[WARN] Score distribution failed: {e}')\n"
]})

# --------------- CELL 13: FINAL SUMMARY ---------------
cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[
    "log('')\n",
    "log('=' * 60)\n",
    "log('PHASE 3 EVALUATION COMPLETE')\n",
    "log('=' * 60)\n",
    "try:\n",
    "    log(f'  Overall EER       : {eer*100:.2f}%')\n",
    "    log(f'  AUC               : {roc_auc:.4f}')\n",
    "    log(f'  Optimal Threshold : {opt_thresh:.4f}')\n",
    "    log(f'  Valid samples     : {len(df):,}')\n",
    "    log('')\n",
    "    log('  Output files saved to /kaggle/working:')\n",
    "    for f in ['roc_curve.png', 'codec_eer.png', 'gating_heatmap.png',\n",
    "               'confusion_matrix.png', 'score_distribution.png']:\n",
    "        path = f'/kaggle/working/{f}'\n",
    "        size = os.path.getsize(path)/1024 if os.path.exists(path) else 0\n",
    "        log(f'    {f:<35} ({size:.0f} KB)')\n",
    "except: pass\n",
    "log('=' * 60)\n"
]})

# ====== ASSEMBLE NOTEBOOK ======
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open(NOTEBOOK_PATH, 'w') as f:
    json.dump(notebook, f, indent=2)

print(f"SUCCESS: {NOTEBOOK_PATH} generated.")
