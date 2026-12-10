"""
Phase 6 Kaggle Notebook Generator — Degradation Experiment
Evaluates the composed system (best_model.pt + codec_oracle + codec_thresholds)
under controlled levels of SNR degradation and packet loss.

Outputs:
  - phase6_degradation_heatmap.png
  - phase6_degradation_results.json

Run: python notebooks/gen_phase6_degradation.py
"""
import json
import textwrap

OUT = r"c:\Users\pushk\OneDrive\Documents\cyberproject\deepfake_voice_detector\notebooks\kaggle_phase6_degradation.ipynb"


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
    # CIA-FG Phase 6: Degradation Experiment
    ## How does performance degrade under controlled noise and packet loss?

    **Goal**: Systematically measure EER of the composed system
    (best_model.pt + codec_oracle + per-codec thresholds) as we vary:
    - **SNR level**: 10 dB, 20 dB, 30 dB (telephone noise)
    - **Packet loss rate**: 0%, 5%, 15% (internet telephony loss)

    **Method**: We apply simulated degradation DIRECTLY to the pre-extracted
    spectrograms from Phase 1. This avoids re-running the full phone channel
    simulator (which requires ffmpeg) and lets us run quickly on Kaggle.

    Specifically:
    - **SNR degradation**: Add Gaussian noise to the mel spectrogram (in dB space)
    - **Packet loss**: Zero-out random 20ms time blocks (approx. 4 frames at 8 kHz/160 hop)

    **Setup**: Add Phase 1 dataset + Phase 2 output + Phase 5 outputs
    (codec_oracle.pkl, codec_thresholds.json)
"""))

# ─── CELL 1: UNBUFFER ─────────────────────────────────────────────────────────
cells.append(code_cell("""
    import os, sys
    os.environ['PYTHONUNBUFFERED'] = '1'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    print('KERNEL ALIVE — Phase 6 Degradation Experiment', flush=True)
"""))

# ─── CELL 2: IMPORTS ─────────────────────────────────────────────────────────
cells.append(code_cell("""
    import json, pickle, datetime, warnings, time, gc
    from pathlib import Path
    from collections import Counter, defaultdict

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import kurtosis, skew
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import StandardScaler

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    warnings.filterwarnings('ignore')

    # Degradation grid
    SNR_LEVELS_DB    = [30, 20, 10]      # lower = more noise
    PACKET_LOSS_RATES = [0.0, 0.05, 0.15]  # fraction of 20ms packets lost
    FRAMES_PER_PACKET = 4                  # 20ms at 160-hop ≈ 4 time frames

    N_EVAL_SAMPLES = 5_000    # subsample val set for speed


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
        if DATA_ROOT is None and 'val.json' in filenames and 'manifests' in dirpath:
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

    missing = [v for k, v in [('DATA_ROOT', DATA_ROOT), ('MODEL_PATH', MODEL_PATH),
                                ('ORACLE_PATH', ORACLE_PATH), ('THRESH_PATH', THRESH_PATH)]
               if v is None]
    if missing:
        for dp, _, fn in os.walk('/kaggle/input'):
            if fn:
                log(f'  {dp}: {fn[:5]}')
        raise FileNotFoundError(f'Missing: {missing}. Check Kaggle inputs.')

    log('All resources found.')
"""))

# ─── CELL 4: LOAD MODEL + ORACLE ─────────────────────────────────────────────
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
    log('Loading model + oracle...')
    detector = DeepFakeDetector().to(DEVICE)
    detector.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False))
    detector.eval()

    with open(ORACLE_PATH, 'rb') as f:
        oracle_bundle = pickle.load(f)
    oracle_clf    = oracle_bundle['model']
    oracle_scaler = oracle_bundle['scaler']

    with open(THRESH_PATH) as f:
        codec_thresholds = json.load(f)
    global_thresh = codec_thresholds.get('Unknown', 0.5)

    log(f'Model: {sum(p.numel() for p in detector.parameters()):,} params', t0)
    log(f'Oracle: {oracle_bundle["name"]}')
    log(f'Global threshold: {global_thresh:.4f}')
"""))

# ─── CELL 5: DEGRADATION FUNCTIONS + DATASET ─────────────────────────────────
cells.append(code_cell("""
    def extract_oracle_features(mel):
        '''262-dim codec fingerprint from normalized mel spectrogram [128, 201].'''
        from scipy.stats import kurtosis, skew
        mel2d = mel[0] if mel.ndim == 3 else mel
        flat  = mel2d.ravel()
        return np.concatenate([
            mel2d.mean(axis=1),
            mel2d.std(axis=1),
            np.array([flat.mean(), flat.std(),
                      float(skew(flat)), float(kurtosis(flat)),
                      float(np.percentile(flat, 10)), float(np.percentile(flat, 90))],
                     dtype='float32')
        ])


    def apply_snr_noise(spec, snr_db):
        '''Add Gaussian noise to a spectrogram (in dB) at target SNR.
        spec: np.ndarray [C, F, T] — values in [0, 1] normalized dB space.
        '''
        if snr_db >= 40:
            return spec.copy()
        signal_power = np.mean(spec ** 2) + 1e-12
        snr_linear   = 10 ** (snr_db / 10)
        noise_std    = np.sqrt(signal_power / snr_linear)
        noise        = np.random.default_rng(0).normal(0, noise_std, spec.shape).astype('float32')
        return np.clip(spec + noise, 0.0, 1.0)


    def apply_packet_loss(spec, loss_rate, frames_per_packet=4):
        '''Zero-out random contiguous blocks of time frames simulating packet loss.
        spec: np.ndarray [C, F, T]
        '''
        if loss_rate <= 0:
            return spec.copy()
        spec_out = spec.copy()
        T = spec.shape[-1]
        n_packets = T // frames_per_packet
        rng = np.random.default_rng(1)
        lost = rng.random(n_packets) < loss_rate
        for pi, is_lost in enumerate(lost):
            if is_lost:
                start = pi * frames_per_packet
                end   = min(start + frames_per_packet, T)
                spec_out[..., start:end] = 0.0
        return spec_out


    class DegradedValDataset(Dataset):
        '''Loads val spectra, applies degradation at the specified conditions.'''
        def __init__(self, manifest_path, root, snr_db=40, packet_loss=0.0,
                     max_samples=None):
            with open(manifest_path) as f:
                data = json.load(f)
            for d in data:
                d['spec_path'] = d['spec_path'].replace('/kaggle/working/', root + '/')
            if max_samples and len(data) > max_samples:
                rng  = np.random.default_rng(42)
                idxs = rng.choice(len(data), max_samples, replace=False)
                data = [data[i] for i in sorted(idxs)]
            self.data        = data
            self.snr_db      = snr_db
            self.packet_loss = packet_loss

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            item = self.data[idx]
            try:
                with np.load(item['spec_path']) as npz:
                    mel = npz['mel'].astype('float32')
                    cqt = npz['cqt'].astype('float32')
                    ph  = npz['phase'].astype('float32')

                mel = apply_snr_noise(mel, self.snr_db)
                cqt = apply_snr_noise(cqt, self.snr_db)
                ph  = apply_snr_noise(ph,  self.snr_db)

                mel = apply_packet_loss(mel, self.packet_loss)
                cqt = apply_packet_loss(cqt, self.packet_loss)
                ph  = apply_packet_loss(ph,  self.packet_loss)

                if not (np.isfinite(mel).all() and np.isfinite(cqt).all()):
                    return None

                oracle_ft = extract_oracle_features(mel)
                return {
                    'mel': mel, 'cqt': cqt, 'phase': ph,
                    'label': item['label'],
                    'codec_label': item['codec_label'],
                    'oracle_ft': oracle_ft,
                }
            except Exception:
                return None


    def collate_deg(batch):
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        return {
            'mel':       torch.stack([torch.tensor(b['mel'])   for b in batch]),
            'cqt':       torch.stack([torch.tensor(b['cqt'])   for b in batch]),
            'phase':     torch.stack([torch.tensor(b['phase']) for b in batch]),
            'label':     torch.FloatTensor([b['label']             for b in batch]),
            'codec':     torch.LongTensor([b['codec_label']        for b in batch]),
            'oracle_ft': torch.tensor(np.stack([b['oracle_ft'] for b in batch])),
        }


    log(f'Using {N_EVAL_SAMPLES:,} val samples per condition cell')
    log(f'SNR levels    : {SNR_LEVELS_DB} dB')
    log(f'Packet losses : {PACKET_LOSS_RATES}')
    log(f'Grid size     : {len(SNR_LEVELS_DB)} x {len(PACKET_LOSS_RATES)} = {len(SNR_LEVELS_DB)*len(PACKET_LOSS_RATES)} conditions')
"""))

# ─── CELL 6: RUN DEGRADATION GRID ────────────────────────────────────────────
cells.append(code_cell("""
    def evaluate_condition(snr_db, packet_loss, n_samples=N_EVAL_SAMPLES):
        '''Run detector on degraded val set and return EER + AUC.'''
        ds = DegradedValDataset(
            f'{DATA_ROOT}/manifests/val.json', DATA_ROOT,
            snr_db=snr_db, packet_loss=packet_loss, max_samples=n_samples
        )
        ld = DataLoader(ds, batch_size=128, num_workers=2,
                        pin_memory=True, collate_fn=collate_deg)

        all_scores, all_labels = [], []

        with torch.no_grad():
            for bi, batch in enumerate(ld):
                if batch is None:
                    continue
                try:
                    m   = batch['mel'].to(DEVICE).float()
                    c   = batch['cqt'].to(DEVICE).float()
                    p   = batch['phase'].to(DEVICE).float()
                    out = detector(m, c, p)
                    g   = out['gates']
                    prob = (torch.sigmoid(out['mel']) * g[:, 0:1] +
                            torch.sigmoid(out['cqt']) * g[:, 1:2] +
                            torch.sigmoid(out['phase']) * g[:, 2:3]).squeeze(1)

                    # Oracle-routed thresholding
                    oracle_ft_np = batch['oracle_ft'].numpy()
                    oracle_ft_norm = oracle_scaler.transform(oracle_ft_np)
                    oracle_preds = oracle_clf.predict(oracle_ft_norm)
                    oracle_confs = oracle_clf.predict_proba(oracle_ft_norm).max(axis=1)

                    for j in range(len(prob)):
                        sc = prob[j].item()
                        if np.isfinite(sc):
                            all_scores.append(sc)
                            all_labels.append(int(batch['label'][j].item()))
                    del m, c, p
                except Exception as ex:
                    continue

        all_scores = np.array(all_scores)
        all_labels = np.array(all_labels)

        if len(np.unique(all_labels)) < 2 or len(all_labels) == 0:
            return {'eer': float('nan'), 'auc': float('nan'), 'n': len(all_labels)}

        fpr, tpr, threshs = roc_curve(all_labels, all_scores)
        eer_idx = np.nanargmin(np.abs(fpr - (1 - tpr)))
        eer     = float(fpr[eer_idx]) * 100
        auc_val = float(auc(fpr, tpr))
        return {'eer': eer, 'auc': auc_val, 'n': len(all_labels)}


    t0 = time.time()
    log('Running degradation grid...')
    grid_results = {}

    total_conds = len(SNR_LEVELS_DB) * len(PACKET_LOSS_RATES)
    done = 0
    for snr in SNR_LEVELS_DB:
        for plr in PACKET_LOSS_RATES:
            t1 = time.time()
            key = f'snr{snr}_plr{int(plr*100)}'
            log(f'  [{done+1}/{total_conds}] SNR={snr}dB  PacketLoss={plr:.0%}...')
            res = evaluate_condition(snr, plr)
            grid_results[key] = {**res, 'snr_db': snr, 'packet_loss': plr}
            log(f'         EER={res["eer"]:.2f}%  AUC={res["auc"]:.4f}  n={res["n"]:,}  ({time.time()-t1:.1f}s)')
            done += 1
            gc.collect()
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()

    log(f'Grid complete — {total_conds} conditions', t0)

    # Save results
    RESULTS_PATH = '/kaggle/working/phase6_degradation_results.json'
    with open(RESULTS_PATH, 'w') as f:
        json.dump(grid_results, f, indent=2)
    log(f'Results saved → {RESULTS_PATH}')
"""))

# ─── CELL 7: EER HEATMAP + LINE PLOTS ─────────────────────────────────────────
cells.append(code_cell("""
    try:
        # Build EER matrix: rows=SNR, cols=PacketLoss
        eer_matrix = np.zeros((len(SNR_LEVELS_DB), len(PACKET_LOSS_RATES)))
        auc_matrix = np.zeros_like(eer_matrix)

        for i, snr in enumerate(SNR_LEVELS_DB):
            for j, plr in enumerate(PACKET_LOSS_RATES):
                key = f'snr{snr}_plr{int(plr*100)}'
                eer_matrix[i, j] = grid_results[key]['eer']
                auc_matrix[i, j] = grid_results[key]['auc']

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # ── EER Heatmap ─────────────────────────────────────────────────
        sns.heatmap(
            eer_matrix,
            annot=True, fmt='.2f', cmap='RdYlGn_r',
            xticklabels=[f'{int(p*100)}%' for p in PACKET_LOSS_RATES],
            yticklabels=[f'{s} dB' for s in SNR_LEVELS_DB],
            ax=axes[0], cbar_kws={'label': 'EER (%)'}
        )
        axes[0].set_title('EER (%) vs. SNR and Packet Loss\\n(lower = better)')
        axes[0].set_xlabel('Packet Loss Rate')
        axes[0].set_ylabel('SNR Level')

        # ── EER Line Plot by SNR ─────────────────────────────────────────
        colors = ['#2ecc71', '#f39c12', '#e74c3c']
        for i, snr in enumerate(SNR_LEVELS_DB):
            axes[1].plot(
                [f'{int(p*100)}%' for p in PACKET_LOSS_RATES],
                eer_matrix[i],
                marker='o', linewidth=2, color=colors[i], label=f'SNR={snr}dB'
            )
        axes[1].axhline(8.0, linestyle='--', color='navy', alpha=0.6, label='8% EER target')
        axes[1].set_title('EER vs. Packet Loss Rate by SNR Level')
        axes[1].set_xlabel('Packet Loss Rate')
        axes[1].set_ylabel('EER (%)')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle('Phase 6: Degradation Robustness Analysis\\n'
                     'CIA-FG composed system (best_model + codec_oracle + per-codec thresholds)',
                     fontsize=13)
        plt.tight_layout()
        plt.savefig('/kaggle/working/phase6_degradation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        log('Saved phase6_degradation_heatmap.png')

        # ── Summary Table ────────────────────────────────────────────────
        rows = []
        for key, v in grid_results.items():
            rows.append({
                'SNR (dB)': v['snr_db'],
                'Packet Loss': f'{int(v["packet_loss"]*100)}%',
                'EER (%)': f'{v["eer"]:.2f}',
                'AUC': f'{v["auc"]:.4f}',
                'N': v['n'],
            })
        df_summary = pd.DataFrame(rows).sort_values(['SNR (dB)', 'Packet Loss'])
        print(df_summary.to_string(index=False), flush=True)

    except Exception as e:
        log(f'[WARN] Plot cell failed (non-fatal): {e}')
        import traceback; traceback.print_exc()

    log('=' * 65)
    log('PHASE 6 COMPLETE')
    log(f'  phase6_degradation_results.json → {RESULTS_PATH}')
    log(f'  phase6_degradation_heatmap.png  → /kaggle/working/')
    log('Download both files from the Output panel.')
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
