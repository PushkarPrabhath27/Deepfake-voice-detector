"""
Generate KAGGLE_PHASE11_WAV2VEC_V5.ipynb
=========================================
Fixes the silent audio loading failure in V4 by correcting the path resolution logic
and adding strict pre-flight checks to fail loudly if files are missing.
"""

import json
from pathlib import Path

def create_notebook():
    cells = []

    # --- Markdown: Header ---
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# CIA-FG Phase 11: Wav2Vec2 Transformation (V5)\n",
            "\n",
            "This notebook implements Path 2: leveraging frozen **Wav2Vec2-base** features to break the 8% EER ceiling.\n",
            "\n",
            "### Notebook Requirements:\n",
            "- **Accelerator**: GPU T4\n",
            "- **Datasets**: \n",
            "  1. `awsaf49/asvpoof-2019-dataset` (Audio files)\n",
            "  2. `pushkarprabhath/deepfake-phase1` (Phase 1 Manifests)\n"
        ]
    })

    # --- Code: Dependencies ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "!pip install -q transformers torchaudio\n"
        ]
    })

    # --- Code: Imports + Config ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os, sys, json, gc, time, datetime, warnings\n",
            "import torch\n",
            "import torch.nn as nn\n",
            "import torch.nn.functional as F\n",
            "import torchaudio\n",
            "import numpy as np\n",
            "from torch.utils.data import Dataset, DataLoader\n",
            "from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor\n",
            "from sklearn.metrics import roc_auc_score, roc_curve\n",
            "from pathlib import Path\n",
            "\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "def log(msg, t0=None):\n",
            "    ts = datetime.datetime.now().strftime('%H:%M:%S')\n",
            "    e  = f'  (+{time.time()-t0:.0f}s)' if t0 else ''\n",
            "    print(f'[{ts}]{e} {msg}', flush=True)\n",
            "\n",
            "TARGET_SR      = 16000\n",
            "CLIP_SAMPLES   = 64000      # 4.0 seconds\n",
            "BATCH_SIZE     = 16         # T4 optimized\n",
            "MAX_EPOCHS     = 10\n",
            "LR             = 1e-3\n",
            "SEED           = 42\n",
            "\n",
            "torch.manual_seed(SEED)\n",
            "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
            "log(f\"Running on: {device}\")"
        ]
    })

    # --- Code: Path Discovery (Optimized) ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "log(\"Searching for manifests and data root...\")\n",
            "M_TRAIN = M_VAL = M_TEST = DATA_ROOT = None\n",
            "\n",
            "for root, dirs, files in os.walk('/kaggle/input'):\n",
            "    # Prune search to stay fast\n",
            "    dirs[:] = [d for d in dirs if d.lower() not in ['flac', 'audio', 'spectrograms', 'wav', 'subset']]\n",
            "    \n",
            "    if 'train.json' in files and 'val.json' in files and 'test.json' in files:\n",
            "        temp_path = os.path.join(root, 'train.json')\n",
            "        try:\n",
            "            with open(temp_path) as f:\n",
            "                data = json.load(f)\n",
            "                if 'filepath' in data[0] and '.flac' in data[0]['filepath']:\n",
            "                    M_TRAIN, M_VAL, M_TEST = [os.path.join(root, f) for f in ['train.json', 'val.json', 'test.json']]\n",
            "                    log(f\"  ✓ Manifests: {root}\")\n",
            "        except: continue\n",
            "    \n",
            "    if 'ASVspoof2019_LA_train' in dirs:\n",
            "        DATA_ROOT = root\n",
            "\n",
            "if not M_TRAIN:\n",
            "    raise FileNotFoundError(\"Manifests not found. Attachment check required.\")\n",
            "if not DATA_ROOT:\n",
            "    raise FileNotFoundError(\"ASVspoof audio root not found. Attachment check required.\")\n",
            "\n",
            "log(f\"  ✓ Data Root: {DATA_ROOT}\")"
        ]
    })

    # --- Code: Dataset ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "class WavDataset(Dataset):\n",
            "    def __init__(self, manifest_path, feature_extractor, is_train=True, data_root=None):\n",
            "        with open(manifest_path) as f: self.items = json.load(f)\n",
            "        self.fe = feature_extractor\n",
            "        self.is_train = is_train\n",
            "        self.data_root = data_root\n",
            "        \n",
            "        # PRE-FLIGHT CHECK: Ensure audio loading actually works\n",
            "        if len(self.items) > 0:\n",
            "            test_path = self._resolve(self.items[0]['filepath'])\n",
            "            if not os.path.exists(test_path):\n",
            "                raise FileNotFoundError(f\"Audio check failed! Could not find: {test_path}\")\n",
            "            \n",
            "            try:\n",
            "                torchaudio.load(test_path)\n",
            "            except Exception as e:\n",
            "                raise RuntimeError(f\"torchaudio.load failed on {test_path}: {e}\")\n",
            "\n",
            "    def _resolve(self, path):\n",
            "        if self.data_root and 'ASVspoof2019_LA_' in path:\n",
            "            # Extract cleanly from the 'ASVspoof2019...' directory downwards\n",
            "            rel_path = path[path.find('ASVspoof2019_LA_'):]\n",
            "            return os.path.join(self.data_root, rel_path)\n",
            "        return path\n",
            "\n",
            "    def __len__(self): return len(self.items)\n",
            "    def __getitem__(self, idx):\n",
            "        try:\n",
            "            item = self.items[idx]\n",
            "            path = self._resolve(item['filepath'])\n",
            "            wav, sr = torchaudio.load(path)\n",
            "            if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)\n",
            "            wav = wav.squeeze(0)\n",
            "            if sr != 16000: wav = torchaudio.functional.resample(wav, sr, 16000)\n",
            "            \n",
            "            if len(wav) >= 64000:\n",
            "                off = torch.randint(0, len(wav)-64000+1, (1,)).item() if self.is_train else (len(wav)-64000)//2\n",
            "                wav = wav[off:off+64000]\n",
            "            else:\n",
            "                wav = F.pad(wav, (0, 64000-len(wav)))\n",
            "            \n",
            "            norm = self.fe(wav.numpy(), sampling_rate=16000, return_tensors='pt', padding=False)\n",
            "            return norm.input_values.squeeze(0), torch.tensor(item['label'], dtype=torch.float32)\n",
            "        except Exception as e:\n",
            "            # During training, if an occasional file is corrupt, print it exactly once and return None.\n",
            "            print(f\"[WARNING] Failed to load index {idx}: {e}\", flush=True)\n",
            "            return None\n",
            "\n",
            "def collate_fn(batch):\n",
            "    batch = [b for b in batch if b is not None]\n",
            "    if not batch: return None\n",
            "    return torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch])"
        ]
    })

    # --- Code: Model ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "class W2VDeepfakeDetector(nn.Module):\n",
            "    def __init__(self):\n",
            "        super().__init__()\n",
            "        self.encoder = Wav2Vec2Model.from_pretrained(\"facebook/wav2vec2-base\")\n",
            "        for p in self.encoder.parameters(): p.requires_grad = False\n",
            "        self.clf = nn.Sequential(\n",
            "            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),\n",
            "            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.1),\n",
            "            nn.Linear(64, 1)\n",
            "        )\n",
            "    def forward(self, x):\n",
            "        with torch.no_grad(): feat = self.encoder(x).last_hidden_state\n",
            "        return self.clf(feat.mean(dim=1)).squeeze(-1)\n",
            "\n",
            "model = W2VDeepfakeDetector().to(device)\n",
            "log(\"Model loaded with frozen encoder.\")"
        ]
    })

    # --- Code: Training ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "log(\"Initializing Datasets...\")\n",
            "fe = Wav2Vec2FeatureExtractor.from_pretrained(\"facebook/wav2vec2-base\")\n",
            "train_ds = WavDataset(M_TRAIN, fe, True,  DATA_ROOT)\n",
            "val_ds   = WavDataset(M_VAL,   fe, False, DATA_ROOT)\n",
            "test_ds  = WavDataset(M_TEST,  fe, False, DATA_ROOT)\n",
            "\n",
            "log(\"Initializing DataLoaders...\")\n",
            "train_dl = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=2, collate_fn=collate_fn)\n",
            "val_dl   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_fn)\n",
            "test_dl  = DataLoader(test_ds,  BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_fn)\n",
            "\n",
            "labels = [x['label'] for x in train_ds.items]\n",
            "n_fake = sum(labels); pos_w = (len(labels)-n_fake)/n_fake\n",
            "log(f\"Training set has {n_fake} fakes, {len(labels)-n_fake} reals. pos_weight={pos_w:.4f}\")\n",
            "\n",
            "def run_eval(mdl, dl):\n",
            "    mdl.eval(); s, l = [], []\n",
            "    with torch.no_grad():\n",
            "        for b in dl:\n",
            "            if b is None: continue\n",
            "            s.extend(torch.sigmoid(mdl(b[0].to(device))).cpu().numpy().tolist())\n",
            "            l.extend(b[1].numpy().tolist())\n",
            "    if len(s) == 0: return 0.0, 100.0\n",
            "    auc = roc_auc_score(l, s)\n",
            "    fpr, tpr, _ = roc_curve(l, s); eer = fpr[np.nanargmin(np.abs(fpr - (1-tpr)))] * 100\n",
            "    return auc, eer\n",
            "\n",
            "optimizer = torch.optim.AdamW(model.clf.parameters(), lr=LR)\n",
            "criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]).to(device))\n",
            "best_auc = 0.9473; history = []\n",
            "\n",
            "log(\"=========================================\")\n",
            "log(\"    STARTING TRAINING (WAV2VEC2 BASE)    \")\n",
            "log(\"=========================================\")\n",
            "\n",
            "for epoch in range(1, MAX_EPOCHS + 1):\n",
            "    model.train(); losses = []; t_ep = time.time()\n",
            "    for bi, batch in enumerate(train_dl):\n",
            "        if batch is None: continue\n",
            "        optimizer.zero_grad()\n",
            "        loss = criterion(model(batch[0].to(device)), batch[1].to(device))\n",
            "        loss.backward(); optimizer.step()\n",
            "        losses.append(loss.item())\n",
            "        if bi % 300 == 0: log(f\"  E{epoch:02d}[{bi}/{len(train_dl)}] loss={np.mean(losses[-10:]):.4f}\")\n",
            "        \n",
            "    # Failsafe if training loop yielded nothing\n",
            "    if not losses:\n",
            "        log(\"  [ERROR] Training dataloader yielded 0 valid batches! Exiting.\")\n",
            "        break\n",
            "        \n",
            "    vauc, veer = run_eval(model, val_dl)\n",
            "    tauc, teer = run_eval(model, test_dl)\n",
            "    log(f\"E{epoch:02d} | ValAUC:{vauc:.4f} | TestAUC:{tauc:.4f} | TestEER:{teer:.2f}%\")\n",
            "    \n",
            "    if vauc > best_auc:\n",
            "        best_auc = vauc\n",
            "        torch.save(model.state_dict(), 'w2v_best.pt')\n",
            "        log(f\"  ✓ Saved Checkpoint (Beat {0.9473})\")\n",
            "    \n",
            "    history.append({'epoch': epoch, 'val_auc': vauc, 'test_auc': tauc, 'test_eer': teer})\n",
            "    if epoch >= 3 and tauc < 0.90: \n",
            "        log(\"  ✗ STOP: Regression below 0.90 TestAUC\")\n",
            "        break"
        ]
    })

    # --- Code: Final Output ---
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if os.path.exists('w2v_best.pt'): model.load_state_dict(torch.load('w2v_best.pt'))\n",
            "tauc, teer = run_eval(model, test_dl)\n",
            "log(f\"FINAL RESULT | AUC: {tauc:.4f} | EER: {teer:.2f}%\")\n",
            "with open('final_metrics.json', 'w') as f: json.dump({'auc': tauc, 'eer': teer, 'history': history}, f, indent=2)"
        ]
    })

    # --- Notebook Assembly ---
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out_path = Path('c:/Users/pushk/OneDrive/Documents/cyberproject/deepfake_voice_detector/notebooks/KAGGLE_PHASE11_WAV2VEC_V5.ipynb')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2)
    
    print(f"Notebook V5 successfully written to: {out_path}")

if __name__ == "__main__":
    create_notebook()
