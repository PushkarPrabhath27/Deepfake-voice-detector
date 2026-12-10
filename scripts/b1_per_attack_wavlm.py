import json, csv
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import os
import glob

SCORES_FILE   = 'Results/phase15outputs/wavlm_scores.txt'
OUT_DIR       = 'Results/phase15outputs'

# Fallback to test.json if protocol is not manually defined
PROTOCOL_FILE = ''
prots = glob.glob('**/ASVspoof2019.LA.cm.eval.trl.txt', recursive=True)
if prots: PROTOCOL_FILE = prots[0]

VOCODER_MAP = {
    'A07': 'Griffin-Lim',
    'A08': 'Neural Vocoder (WaveNet)',
    'A09': 'Griffin-Lim',
    'A10': 'Neural Vocoder (WaveRNN)',
    'A11': 'Griffin-Lim',
    'A12': 'Neural Vocoder (WaveNet)',
    'A13': 'Griffin-Lim',
    'A14': 'Neural Vocoder (WaveGlow)',
    'A15': 'Neural Vocoder (Hybrid)',
    'A16': 'Waveform Concatenation',
    'A17': 'Neural Vocoder (Hybrid)',
    'A18': 'Waveform Filter',
    'A19': 'Neural Vocoder (WaveRNN)',
    '-':   'Bonafide (Real)'
}

def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.argmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2) * 100

def compute_mindcf(scores, labels, p_target=0.05):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    dcf = fnr * p_target + fpr * (1 - p_target)
    return float(dcf.min())

# Load scores
score_dict = {}
with open(SCORES_FILE) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            score_dict[parts[0]] = float(parts[1])

print(f"Loaded {len(score_dict)} WavLM scores")

# Load protocol
protocol = []
if PROTOCOL_FILE and os.path.exists(PROTOCOL_FILE):
    with open(PROTOCOL_FILE) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                utt_id    = parts[1] if parts[0].startswith('LA_') and len(parts[1])>1 else parts[0]
                if len(parts) == 5:
                    utt_id = parts[1]
                    attack_id = parts[3]
                    label = 0 if parts[4] == 'bonafide' else 1
                else:
                    utt_id = parts[0]
                    attack_id = parts[3]
                    label = 0 if parts[4] == 'bonafide' else 1
                if utt_id in score_dict:
                    protocol.append({
                        'utt_id':    utt_id,
                        'attack_id': attack_id,
                        'label':     label,
                        'score':     score_dict[utt_id]
                    })
else:
    print("Fallback to test.json for protocol")
    with open('Results/phase1outputs/test.json') as f:
        manifest = json.load(f)
        for item in manifest:
            path = item.get('audio_path', item.get('path', ''))
            utt_id = item.get('clip_id', path.split('/')[-1].split('.')[0])
            label = item.get('label', 0)
            attack_id = item.get('attack_type', '-' if label == 0 else 'Unknown')
            if attack_id in ['bona_fide', 'A00']: attack_id = '-'
            if utt_id in score_dict:
                protocol.append({
                    'utt_id': utt_id,
                    'attack_id': attack_id,
                    'label': label,
                    'score': score_dict[utt_id]
                })

print(f"Matched {len(protocol)} protocol entries")

# Compute per-attack metrics
results = {}
all_attacks = sorted(set(p['attack_id'] for p in protocol))

print(f"\\n{'Attack':<8} {'Vocoder':<32} {'N':>6} {'EER%':>8} {'minDCF':>8} {'AUC':>7}")
print("─" * 75)

for attack_id in all_attacks:
    subset = [p for p in protocol if p['attack_id'] == attack_id]
    scores = np.array([p['score'] for p in subset])
    labels = np.array([p['label'] for p in subset])
    
    if len(np.unique(labels)) < 2:
        real_entries = [p for p in protocol if p['label'] == 0]
        combined = subset + real_entries
        scores = np.array([p['score'] for p in combined])
        labels = np.array([p['label'] for p in combined])
    
    if len(np.unique(labels)) < 2: continue
    
    eer    = compute_eer(scores, labels)
    mindcf = compute_mindcf(scores, labels)
    auc    = roc_auc_score(labels, scores)
    
    results[attack_id] = {
        'eer': round(eer, 4), 'mindcf': round(mindcf, 6),
        'auc': round(auc, 6), 'n_samples': len(subset),
        'vocoder': VOCODER_MAP.get(attack_id, 'Unknown')
    }
    
    v = VOCODER_MAP.get(attack_id, 'Unknown')
    print(f"{attack_id:<8} {v:<32} {len(subset):>6} "
          f"{eer:>7.2f}% {mindcf:>8.4f} {auc:>7.4f}")

sorted_by_eer = sorted(
    [(k, v) for k, v in results.items() if k != '-'],
    key=lambda x: x[1]['eer']
)
if sorted_by_eer:
    print(f"\\nEasiest: {sorted_by_eer[0][0]} "
          f"({sorted_by_eer[0][1]['vocoder']}) — "
          f"EER {sorted_by_eer[0][1]['eer']:.2f}%")
    print(f"Hardest: {sorted_by_eer[-1][0]} "
          f"({sorted_by_eer[-1][1]['vocoder']}) — "
          f"EER {sorted_by_eer[-1][1]['eer']:.2f}%")

os.makedirs(OUT_DIR, exist_ok=True)

with open(f'{OUT_DIR}/per_attack_breakdown_wavlm.json', 'w') as f:
    json.dump(results, f, indent=2)

with open(f'{OUT_DIR}/per_attack_table_wavlm.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['attack_id','vocoder','n_samples','eer','mindcf','auc'])
    for k, v in results.items():
        w.writerow([k, v['vocoder'], v['n_samples'],
                    v['eer'], v['mindcf'], v['auc']])

latex_rows = []
for k, v in sorted(results.items()):
    if k == '-': continue
    row = (f"  {k} & {v['vocoder']} & {v['n_samples']} & "
           f"{v['eer']:.2f} & {v['mindcf']:.4f} & {v['auc']:.4f} \\\\\\\\")
    latex_rows.append(row)

latex = r"""\begin{table}[t]
\centering
\caption{Per-Attack EER and minDCF: WavLM-base-plus on ASVspoof 2019 LA}
\label{tab:per_attack}
\begin{tabular}{llrrrr}
\toprule
Attack & Vocoder Type & N & EER (\%) & minDCF & AUC \\
\midrule
""" + "\n".join(latex_rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""

with open(f'{OUT_DIR}/per_attack_table_wavlm.tex', 'w') as f:
    f.write(latex)

print(f"\\nSaved: per_attack_breakdown_wavlm.json")
print(f"Saved: per_attack_table_wavlm.tex")
