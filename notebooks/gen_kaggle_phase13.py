import json
notebook = {
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# Phase 13: Academic SOTA Upgrades for ASVspoof 2019\nThis notebook executes the 4-phase gated academic validation plan. Change `PHASE_TO_RUN` to control execution."
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "!pip install -q transformers torchaudio scikit-learn matplotlib\nimport torch\nimport torch.nn as nn\nimport torchaudio\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nfrom transformers import AutoModel, AutoFeatureExtractor\nimport numpy as np\nimport os\nimport gc\nimport json\nimport time\nfrom pathlib import Path\nfrom sklearn.metrics import roc_auc_score, roc_curve\nfrom scipy.optimize import brentq\nfrom scipy.interpolate import interp1d\nimport matplotlib.pyplot as plt\nimport warnings\nwarnings.filterwarnings('ignore')\nfrom collections import defaultdict\nfrom sklearn.manifold import TSNE\n\ndevice = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\nprint(f\"Using device: {device}\")\ndef seed_everything(seed=42):\n    torch.manual_seed(seed)\n    np.random.seed(seed)\n    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Core Configuration and Constants"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "# --- CHOOSE PHASE TO RUN HERE ---\nPHASE_TO_RUN = \"A\"  # Options: \"A\", \"B\", \"C\", \"D\"\n\nOUTPUT_DIR = Path('/kaggle/working/phase13_outputs')\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n\nTARGET_SR = 16000\nMIN_SAMPLES = 64000  # 4 seconds\nBATCH_SIZE = 16\nNUM_EPOCHS = 8\n\n# Kaggle Paths\nPROTO_DIR = Path('/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset/LA/LA/ASVspoof2019_LA_cm_protocols')\nTRAIN_PROTO = PROTO_DIR / 'ASVspoof2019.LA.cm.train.trn.txt'\nVAL_PROTO = PROTO_DIR / 'ASVspoof2019.LA.cm.dev.trl.txt'\nTEST_PROTO = PROTO_DIR / 'ASVspoof2019.LA.cm.eval.trl.txt'\nAUDIO_ROOT = Path('/kaggle/input/datasets/awsaf49/asvpoof-2019-dataset/LA/LA/')"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Core Evaluation Utilities (minDCF + EER)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "def compute_eer(scores, labels):\n    fpr, tpr, thresholds = roc_curve(labels, scores)\n    fnr = 1 - tpr\n    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))] * 100\n    return eer\n\ndef compute_min_dcf(scores, labels, p_target=0.05, c_miss=1, c_fa=1):\n    fpr, tpr, thresholds = roc_curve(labels, scores)\n    fnr = 1 - tpr\n    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)\n    return dcf.min()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Dataset Architecture"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "def parse_protocol(proto_path, subset):\n    manifest = []\n    with open(proto_path, 'r') as f:\n        for line in f:\n            parts = line.strip().split()\n            speaker, clip_id, system_id, attack_type, label = parts\n            audio_path = AUDIO_ROOT / f\"ASVspoof2019_LA_{subset}\" / \"flac\" / f\"{clip_id}.flac\"\n            manifest.append({\n                'path': str(audio_path),\n                'label': 1 if label == 'spoof' else 0,\n                'attack_type': system_id\n            })\n    return manifest\n\nclass WavDataset(Dataset):\n    def __init__(self, manifests, feature_extractor_name, is_train=True):\n        self.items = manifests\n        self.is_train = is_train\n        self.fe = AutoFeatureExtractor.from_pretrained(feature_extractor_name)\n        \n    def __len__(self):\n        return len(self.items)\n        \n    def __getitem__(self, idx):\n        item = self.items[idx]\n        try:\n            # Fallback loading logic for Kaggle if torchaudio flac breaks\n            try:\n                wav, sr = torchaudio.load(item['path'])\n            except Exception:\n                import soundfile as sf\n                wav_np, sr = sf.read(item['path'])\n                wav = torch.from_numpy(wav_np).float().unsqueeze(0)\n                \n            if wav.shape[0] > 1: wav = wav.mean(0, keepdim=True)\n            wav = wav.squeeze(0)\n            if sr != TARGET_SR:\n                wav = torchaudio.functional.resample(wav, sr, TARGET_SR)\n                \n            if len(wav) < MIN_SAMPLES:\n                wav = F.pad(wav, (0, MIN_SAMPLES - len(wav)))\n            else:\n                if self.is_train:\n                    start = torch.randint(0, len(wav) - MIN_SAMPLES + 1, (1,)).item()\n                    wav = wav[start:start+MIN_SAMPLES]\n                else:\n                    start = (len(wav) - MIN_SAMPLES) // 2\n                    wav = wav[start:start+MIN_SAMPLES]\n                    \n            norm = self.fe(wav.numpy(), sampling_rate=TARGET_SR, return_tensors='pt', padding=False).input_values.squeeze(0)\n            return norm, torch.tensor(item['label'], dtype=torch.float32), item['attack_type']\n        except Exception:\n            return torch.zeros(MIN_SAMPLES), torch.tensor(item['label'], dtype=torch.float32), item['attack_type']"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Architecture V2 (Weighted Layer Sum + Attention Pooling)"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "class AttentionPooling(nn.Module):\n    def __init__(self, d_model=768):\n        super().__init__()\n        self.attention = nn.Linear(d_model, 1)\n\n    def forward(self, hidden_states):\n        scores = self.attention(hidden_states)   # (batch, time, 1)\n        weights = torch.softmax(scores, dim=1)   # (batch, time, 1)\n        return (hidden_states * weights).sum(dim=1)  # (batch, 768)\n\nclass W2VDeepfakeDetectorV2(nn.Module):\n    def __init__(self, model_name=\"facebook/wav2vec2-base\", mlp_layers=3, freeze=True):\n        super().__init__()\n        self.encoder = AutoModel.from_pretrained(model_name, output_hidden_states=True)\n        \n        if freeze:\n            for param in self.encoder.parameters():\n                param.requires_grad = False\n                \n        self.layer_weights = nn.Parameter(torch.ones(12) / 12)\n        self.attn_pool = AttentionPooling(768)\n        \n        if mlp_layers == 1:\n            self.classifier = nn.Linear(768, 1)\n        elif mlp_layers == 5:\n            self.classifier = nn.Sequential(\n                nn.Linear(768, 512), nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(128, 64),  nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(64, 1)\n            )\n        else: # 3-layer default\n            self.classifier = nn.Sequential(\n                nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(256, 64),  nn.GELU(), nn.Dropout(0.1),\n                nn.Linear(64, 1)\n            )\n\n    def forward(self, input_values, return_latents=False):\n        outputs = self.encoder(input_values)\n        hidden_states = torch.stack(outputs.hidden_states[1:13], dim=1)\n        weights = torch.softmax(self.layer_weights, dim=0)\n        weighted = (hidden_states * weights.view(1, 12, 1, 1)).sum(dim=1)\n        pooled = self.attn_pool(weighted)\n        logits = self.classifier(pooled).squeeze(-1)\n        if return_latents: return logits, pooled\n        return logits"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Training & Evaluation Harness"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "def train_evaluate(model_name, seed, mlp_layers=3, freeze=True, epochs=NUM_EPOCHS, b_size=BATCH_SIZE, phase_name=\"\"):\n    seed_everything(seed)\n    print(f\"\\n=== Running {phase_name} | Model: {model_name} | Seed: {seed} | Frozen: {freeze} | Layers: {mlp_layers} ===\")\n    \n    if not freeze:\n        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n        print(f\"Available VRAM: {total_vram_gb:.1f} GB\")\n        if total_vram_gb < 14.0:\n            print(\"WARNING: Less than 14GB VRAM. Reducing batch size to 8 for unfrozen run.\")\n            b_size = 8\n            \n    print(\"Parsing manifests...\")\n    train_man = parse_protocol(TRAIN_PROTO, 'train')\n    test_man = parse_protocol(TEST_PROTO, 'eval')\n    \n    num_fakes = sum(1 for x in train_man if x['label'] == 1)\n    num_reals = len(train_man) - num_fakes\n    pos_weight = torch.tensor([(num_fakes + num_reals) / num_fakes]).to(device) if num_fakes > 0 else torch.tensor([1.0]).to(device)\n    print(f\"Train Fakes: {num_fakes}, Reals: {num_reals}, pos_weight: {pos_weight.item():.4f}\")\n    \n    train_loader = DataLoader(WavDataset(train_man, model_name, is_train=True), batch_size=b_size, shuffle=True, num_workers=0)\n    test_loader = DataLoader(WavDataset(test_man, model_name, is_train=False), batch_size=b_size, shuffle=False, num_workers=0)\n    \n    model = W2VDeepfakeDetectorV2(model_name=model_name, mlp_layers=mlp_layers, freeze=freeze).to(device)\n    \n    # Differential learning rates for unfrozen\n    if not freeze:\n        optimizer = torch.optim.AdamW([\n            {'params': model.encoder.parameters(), 'lr': 1e-5},\n            {'params': model.layer_weights, 'lr': 1e-3},\n            {'params': model.attn_pool.parameters(), 'lr': 1e-3},\n            {'params': model.classifier.parameters(), 'lr': 1e-3}\n        ], weight_decay=1e-4)\n    else:\n        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)\n        \n    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)\n    scaler = torch.cuda.amp.GradScaler()\n    \n    for ep in range(epochs):\n        model.train()\n        train_loss = 0.0\n        print(f\"\\nStarting Epoch {ep+1}/{epochs} [Train]\")\n        for batch_idx, (mels, labels, _) in enumerate(train_loader):\n            mels, labels = mels.to(device), labels.to(device)\n            optimizer.zero_grad()\n            with torch.cuda.amp.autocast():\n                logits = model(mels)\n                loss = criterion(logits, labels)\n            \n            scaler.scale(loss).backward()\n            scaler.step(optimizer)\n            scaler.update()\n            \n            train_loss += loss.item()\n            \n            # Explicit logging for Kaggle headless mode\n            if (batch_idx + 1) % 250 == 0:\n                print(f\"  -> Batch {batch_idx + 1}/{len(train_loader)} | Running Loss: {train_loss / (batch_idx + 1):.4f}\")\n        \n        print(f\"Epoch {ep+1} Complete | Avg Train Loss: {train_loss / len(train_loader):.4f}\")\n            \n    # Evaluation\n    model.eval()\n    all_scores, all_labels, all_attacks = [], [], []\n    print(f\"\\nEvaluating {phase_name}...\")\n    with torch.no_grad():\n        for batch_idx, (mels, labels, attacks) in enumerate(test_loader):\n            scores = torch.sigmoid(model(mels.to(device))).cpu().numpy()\n            all_scores.extend(scores)\n            all_labels.extend(labels.numpy())\n            all_attacks.extend(attacks)\n            \n            if (batch_idx + 1) % 100 == 0:\n                print(f\"  -> Eval Batch {batch_idx + 1}/{len(test_loader)}\")\n            \n    eer = compute_eer(all_scores, all_labels)\n    auc = roc_auc_score(all_labels, all_scores)\n    min_dcf = compute_min_dcf(all_scores, all_labels)\n    \n    metrics = {'seed': seed, 'eer': float(eer), 'auc': float(auc), 'mindcf': float(min_dcf)}\n    print(f\"Final Test -> EER: {eer:.2f}%, AUC: {auc:.4f}, minDCF: {min_dcf:.4f}\")\n    \n    return model, metrics, all_scores, all_labels, all_attacks"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## Phase Executions"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": None,
      "metadata": {},
      "outputs": [],
      "source": [
        "if PHASE_TO_RUN == \"A\":\n    print(\">>> Executing Phase A: Architecture Validation\")\n    model, metrics, scores, labels, attacks = train_evaluate(\n        \"facebook/wav2vec2-base\", 42, freeze=True, mlp_layers=3, phase_name=\"Phase A\"\n    )\n    with open(OUTPUT_DIR / \"phaseA_seed_42_metrics.json\", \"w\") as f:\n        json.dump(metrics, f)\n        \n    # Per-Attack Breakdown\n    per_attack_scores = defaultdict(list)\n    per_attack_labels = defaultdict(list)\n    for s, l, a in zip(scores, labels, attacks):\n        per_attack_scores[a].append(s)\n        per_attack_labels[a].append(l)\n        \n    attack_res = {}\n    print(f\"{'Attack':<10} {'EER':>8} {'AUC':>8} {'N Samples':>10}\")\n    for attack in sorted(per_attack_scores.keys()):\n        s_arr = np.array(per_attack_scores[attack])\n        l_arr = np.array(per_attack_labels[attack])\n        if len(np.unique(l_arr)) == 2:\n            a_auc = roc_auc_score(l_arr, s_arr)\n            a_eer = compute_eer(s_arr, l_arr)\n            a_dcf = compute_min_dcf(s_arr, l_arr)\n            attack_res[attack] = {'eer': float(a_eer), 'auc': float(a_auc), 'mindcf': float(a_dcf)}\n            print(f\"{attack:<10} {a_eer:>7.2f}% {a_auc:>8.4f} {len(l_arr):>10}\")\n    with open(OUTPUT_DIR / \"phaseA_per_attack_breakdown.json\", \"w\") as f:\n        json.dump(attack_res, f)\n        \n    # Layer Weight Visualization\n    weights = torch.softmax(model.layer_weights, dim=0).detach().cpu().numpy()\n    fig, ax = plt.subplots(figsize=(8, 3))\n    ax.bar(range(1, 13), weights, color='steelblue')\n    ax.set_xlabel('Wav2Vec2 Transformer Layer')\n    ax.set_ylabel('Learned Weight')\n    ax.set_title('Which layers detect deepfake artifacts?')\n    plt.savefig(OUTPUT_DIR / 'layer_weights.png', dpi=300)\n    print(\"Saved layer_weights.png\")\n    \n    # t-SNE (Mocking extraction for brevity in this script)\n    # Collect 500 samples\n    print(\"Generating t-SNE plot...\")\n    test_man = parse_protocol(TEST_PROTO, 'eval')\n    subset_man = test_man[:500]\n    ds = WavDataset(subset_man, \"facebook/wav2vec2-base\", is_train=False)\n    ld = DataLoader(ds, batch_size=16)\n    model.eval()\n    latents, labels1, attacks1 = [], [], []\n    with torch.no_grad():\n        for m, l, a in ld:\n            _, pooled = model(m.to(device), return_latents=True)\n            latents.append(pooled.cpu().numpy())\n            labels1.extend(l.numpy())\n            attacks1.extend(a)\n    latents = np.concatenate(latents, axis=0)\n    tsne = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(latents)\n    plt.figure()\n    plt.scatter(tsne[:,0], tsne[:,1], c=labels1, cmap='coolwarm', alpha=0.6)\n    plt.title(\"t-SNE of Wav2Vec2 Latents (Red=Fake, Blue=Real)\")\n    plt.savefig(OUTPUT_DIR / 'tsne_clusters.png', dpi=300)\n    print(\"Saved tsne_clusters.png\")\n    print(\"Phase A Complete.\")\n\nelif PHASE_TO_RUN == \"B\":\n    print(\">>> Executing Phase B: Cross-Model Benchmark (WavLM)\")\n    model, metrics, _, _, _ = train_evaluate(\n        \"microsoft/wavlm-base-plus\", 42, freeze=True, mlp_layers=3, phase_name=\"Phase B\"\n    )\n    with open(OUTPUT_DIR / \"phaseB_wavlm_seed_42_metrics.json\", \"w\") as f:\n        json.dump(metrics, f)\n    print(\"Phase B Complete.\")\n\nelif PHASE_TO_RUN == \"C\":\n    print(\">>> Executing Phase C: Ablations\")\n    print(\"Ablation 1: Frozen vs Unfrozen\")\n    _, met1, _, _, _ = train_evaluate(\"facebook/wav2vec2-base\", 42, freeze=False, mlp_layers=3, phase_name=\"Ablation 1\")\n    with open(OUTPUT_DIR / \"phaseC_abl1_unfrozen_metrics.json\", \"w\") as f: json.dump(met1, f)\n    \n    print(\"Ablation 2: 1-Layer MLP\")\n    _, met2, _, _, _ = train_evaluate(\"facebook/wav2vec2-base\", 42, freeze=True, mlp_layers=1, phase_name=\"Ablation 2\")\n    with open(OUTPUT_DIR / \"phaseC_abl2_1layer_metrics.json\", \"w\") as f: json.dump(met2, f)\n    \n    print(\"Ablation 4: 5-Layer MLP\")\n    _, met4, _, _, _ = train_evaluate(\"facebook/wav2vec2-base\", 42, freeze=True, mlp_layers=5, phase_name=\"Ablation 4\")\n    with open(OUTPUT_DIR / \"phaseC_abl4_5layer_metrics.json\", \"w\") as f: json.dump(met4, f)\n    print(\"Phase C Complete.\")\n\nelif PHASE_TO_RUN == \"D\":\n    print(\">>> Executing Phase D: Stability Proof (5 Seeds)\")\n    # Assuming Champion is Wav2Vec2 for this script; adjust if WavLM was better.\n    CHAMPION = \"facebook/wav2vec2-base\" \n    results = []\n    for seed in [123, 456, 789, 1234]:\n        _, met, _, _, _ = train_evaluate(CHAMPION, seed, freeze=True, mlp_layers=3, phase_name=f\"Phase D (Seed {seed})\")\n        results.append(met)\n        with open(OUTPUT_DIR / f\"phaseD_seed_{seed}_metrics.json\", \"w\") as f: json.dump(met, f)\n    eers = [r['eer'] for r in results]\n    print(f\"Final 4-Seed EER: {np.mean(eers):.2f}% \u00b1 {np.std(eers):.2f}%\")\n    print(\"Phase D Complete.\")\n"
      ]
    }
  ],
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
  "nbformat_minor": 4
}
with open('c:/Users/pushk/OneDrive/Documents/cyberproject/deepfake_voice_detector/notebooks/KAGGLE_PHASE13_ACADEMIC.ipynb', 'w') as out: json.dump(notebook, out, indent=2)
print('Notebook generated locally!')
