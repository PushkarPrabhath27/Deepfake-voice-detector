import json, csv, os
from sklearn.metrics import roc_auc_score, roc_curve
import numpy as np

def compute_eer(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    eer_idx = np.argmin(np.abs(fpr - fnr))
    return float(fpr[eer_idx]) * 100

def compute_mindcf(scores, labels, p_target=0.05, c_miss=1, c_fa=1):
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    return float(dcf.min())

VOCODER_MAP = {
    'A07': 'Griffin-Lim',      'A08': 'Neural Vocoder (WaveNet)',
    'A09': 'Griffin-Lim',      'A10': 'Neural Vocoder (WaveRNN)',
    'A11': 'Griffin-Lim',      'A12': 'Neural Vocoder (WaveNet)',
    'A13': 'Griffin-Lim',      'A14': 'Neural Vocoder (WaveGlow)',
    'A15': 'Neural Vocoder',   'A16': 'Waveform Concatenation',
    'A17': 'Neural Vocoder',   'A18': 'Waveform Filter',
    'A19': 'Neural Vocoder (WaveRNN)',
    '-':   'Bonafide (Real)'
}

score_dict = {}
with open('Results/phase14outputs/w2v2_scores.txt') as f:
    for line in f:
        parts = line.strip().split()
        utt_id, score = parts[0], float(parts[1])
        score_dict[utt_id] = score

protocol = []
# Fallback to test.json if protocol txt is not found
import glob
proto_files = glob.glob('**/ASVspoof2019.LA.cm.eval.trl.txt', recursive=True)

if len(proto_files) > 0:
    with open(proto_files[0]) as f:
        for line in f:
            parts = line.strip().split()
            utt_id = parts[1] if parts[0].startswith('LA_') and len(parts[1]) > 1 else parts[0]
            if len(parts) == 5:
                # LA_0000 - - A07 spoof
                utt_id = parts[1]
                attack_id = parts[3]
                label_str = parts[4]
            else:
                utt_id = parts[0]
                attack_id = parts[3]
                label_str = parts[4]
            label = 0 if label_str == "bonafide" else 1
            if utt_id in score_dict:
                protocol.append({
                    'utt_id': utt_id,
                    'attack_id': attack_id,
                    'label': label,
                    'score': score_dict[utt_id]
                })
else:
    print("Using test.json for protocol information")
    with open('Results/phase1outputs/test.json') as f:
        manifest = json.load(f)
        for item in manifest:
            path = item.get('audio_path', item.get('path', ''))
            utt_id = item.get('clip_id', path.split('/')[-1].split('.')[0])
            label = item.get('label', 0)
            attack_id = item.get('attack_type', '-' if label == 0 else 'Unknown')
            if attack_id == 'bona_fide' or attack_id == 'A00': attack_id = '-'
            if utt_id in score_dict:
                protocol.append({
                    'utt_id': utt_id,
                    'attack_id': attack_id,
                    'label': label,
                    'score': score_dict[utt_id]
                })

results = {}
all_attack_ids = sorted(set(p['attack_id'] for p in protocol if p['attack_id'] != '-'))

print(f"{'Attack':<8} {'Vocoder':<30} {'N':>6} {'EER%':>8} {'minDCF':>8} {'AUC':>7}")
print("-" * 75)

for attack_id in all_attack_ids:
    subset = [p for p in protocol if p['attack_id'] == attack_id or p['attack_id'] == '-']
    scores = np.array([p['score'] for p in subset])
    labels = np.array([p['label'] for p in subset])
    
    if len(np.unique(labels)) < 2:
        continue
    
    eer    = compute_eer(scores, labels)
    mindcf = compute_mindcf(scores, labels)
    auc    = roc_auc_score(labels, scores)
    vocoder = VOCODER_MAP.get(attack_id, 'Unknown')
    
    results[attack_id] = {
        'eer': eer, 'mindcf': mindcf, 'auc': auc,
        'n_samples': sum(1 for p in subset if p['attack_id'] == attack_id), 'vocoder': vocoder
    }
    print(f"{attack_id:<8} {vocoder:<30} {results[attack_id]['n_samples']:>6} "
          f"{eer:>7.2f}% {mindcf:>8.4f} {auc:>7.4f}")

sorted_by_eer = sorted(results.items(), key=lambda x: x[1]['eer'])
if len(sorted_by_eer) > 0:
    easiest = sorted_by_eer[0]
    hardest = sorted_by_eer[-1]
    print(f"\nEasiest: {easiest[0]} ({easiest[1]['vocoder']}) — EER {easiest[1]['eer']:.2f}%")
    print(f"Hardest: {hardest[0]} ({hardest[1]['vocoder']}) — EER {hardest[1]['eer']:.2f}%")

os.makedirs('Results/phase14outputs', exist_ok=True)
with open('Results/phase14outputs/per_attack_breakdown.json', 'w') as f:
    json.dump(results, f, indent=2)

with open('Results/phase14outputs/per_attack_table.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['attack_id','vocoder','n_samples','eer','mindcf','auc'])
    writer.writeheader()
    for attack_id, metrics in results.items():
        writer.writerow({'attack_id': attack_id, **metrics})

latex_rows = []
for attack_id, m in results.items():
    row = (f"  {attack_id} & {m['vocoder']} & {m['n_samples']} & "
           f"{m['eer']:.2f} & {m['mindcf']:.4f} & {m['auc']:.4f} \\\\")
    latex_rows.append(row)

latex_table = r"""\begin{table}[h]
\caption{Per-Attack EER and minDCF on ASVspoof 2019 LA Evaluation Set}
\label{tab:per_attack}
\begin{tabular}{llrrrr}
\toprule
Attack & Vocoder & N & EER (\%) & minDCF & AUC \\
\midrule
""" + "\n".join(latex_rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""

with open('Results/phase14outputs/per_attack_table.tex', 'w') as f:
    f.write(latex_table)

print("\nSaved: per_attack_breakdown.json, per_attack_table.csv, per_attack_table.tex")
