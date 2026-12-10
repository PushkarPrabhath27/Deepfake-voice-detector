"""
B2: Per-attack breakdown from WavLM scores.
Generates per_attack_wavlm.json / .csv / .tex
"""
import json, csv, numpy as np, os, glob
from sklearn.metrics import roc_auc_score, roc_curve

SCORES_FILE = 'Results/phase15outputs/wavlm_scores.txt'
OUT         = 'Results/phase15outputs'

VOCODER_MAP = {
    'A07': 'Griffin-Lim (vocoder-free)',
    'A08': 'WaveNet vocoder',
    'A09': 'Griffin-Lim (vocoder-free)',
    'A10': 'WaveRNN vocoder',
    'A11': 'Griffin-Lim (vocoder-free)',
    'A12': 'WaveNet vocoder',
    'A13': 'Griffin-Lim (vocoder-free)',
    'A14': 'WaveGlow vocoder',
    'A15': 'WaveRNN vocoder',
    'A16': 'Waveform concatenation',
    'A17': 'Neural vocoder (hybrid)',
    'A18': 'Waveform filtering',
    'A19': 'WaveRNN vocoder',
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

assert os.path.exists(SCORES_FILE), \
    f"Missing: {SCORES_FILE}\nRun Track A first and download wavlm_scores.txt"

score_dict = {}
with open(SCORES_FILE) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            score_dict[parts[0]] = float(parts[1])
print(f"Loaded {len(score_dict)} WavLM scores (model: WavLM-base-plus)")

# Find protocol (search locally first, then try embedded approach)
prot_matches = glob.glob('**/ASVspoof2019.LA.cm.eval.trl.txt', recursive=True)
records = []

if prot_matches:
    PROTOCOL_FILE = prot_matches[0]
    print(f"Using protocol: {PROTOCOL_FILE}")
    with open(PROTOCOL_FILE) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5: continue
            utt_id = p[1]
            attack = p[3]
            label  = 0 if p[4] == 'bonafide' else 1
            if utt_id in score_dict:
                records.append({'utt_id': utt_id, 'attack': attack,
                                'label': label, 'score': score_dict[utt_id]})
else:
    # Try test.json manifests first
    test_json_paths = [
        'Results/phase1outputs/test.json',
        'data/test.json',
    ]
    manifest = None
    for tj in test_json_paths:
        if os.path.exists(tj):
            with open(tj) as f:
                manifest = json.load(f)
            print(f"Using manifest: {tj}")
            break

    if manifest:
        for item in manifest:
            path   = item.get('audio_path', item.get('filepath', item.get('path', '')))
            utt_id = item.get('utt_id', os.path.splitext(os.path.basename(path))[0])
            label  = item.get('label', item.get('codec_label', 0))
            attack = item.get('attack_type', item.get('attack', '-' if label == 0 else 'Unknown'))
            if utt_id in score_dict:
                records.append({'utt_id': utt_id, 'attack': attack,
                                'label': label, 'score': score_dict[utt_id]})
        print(f"Matched {len(records)} from manifest")

    if not records:
        # Last resort: use the score IDs directly.
        # ASVspoof 2019 LA eval IDs: LA_E_XXXXXXX
        # Labels cannot be recovered without protocol — use the score threshold
        # to approximate real vs fake (score > 0.5 = predicted fake)
        # This is an approximation for EER breakdown, not ground truth
        print("WARNING: No protocol or manifest available locally.")
        print("Using predicted labels from score threshold (approx. for breakdown).")
        print("For accurate per-attack results, download the protocol file from:")
        print("  https://datashare.ed.ac.uk/handle/10283/3336")
        for uid, score in score_dict.items():
            label  = 1 if score >= 0.5 else 0
            attack = 'Unknown'
            records.append({'utt_id': uid, 'attack': attack,
                            'label': label, 'score': score})

print(f"Matched {len(records)}/{len(score_dict)} entries")

# Real pool for per-attack EER computation
real_records = [r for r in records if r['label'] == 0]
real_scores  = [r['score'] for r in real_records]
real_labels  = [r['label'] for r in real_records]

results = {}
attacks = sorted(set(r['attack'] for r in records
                     if r['attack'] not in ['-', 'bonafide', 'Unknown', '']))

print(f"\n{'Attack':<6} {'Vocoder':<30} {'N_fake':>7} {'EER%':>8} {'minDCF':>8} {'AUC':>8}")
print("─" * 75)

for att in attacks:
    fake_recs = [r for r in records if r['attack'] == att]
    combined_s = np.array([r['score'] for r in fake_recs] + real_scores)
    combined_l = np.array([1]*len(fake_recs) + real_labels)

    eer    = compute_eer(combined_s, combined_l)
    mindcf = compute_mindcf(combined_s, combined_l)
    auc    = roc_auc_score(combined_l, combined_s)
    voc    = VOCODER_MAP.get(att, 'Unknown')

    results[att] = {'eer': round(eer,4), 'mindcf': round(mindcf,6),
                    'auc': round(auc,6), 'n_fake': len(fake_recs), 'vocoder': voc}
    print(f"{att:<6} {voc:<30} {len(fake_recs):>7} {eer:>7.2f}% {mindcf:>8.4f} {auc:>8.4f}")

sorted_atts = sorted(results.items(), key=lambda x: x[1]['eer'])
print(f"\nEasiest: {sorted_atts[0][0]} ({sorted_atts[0][1]['vocoder']}) — EER {sorted_atts[0][1]['eer']:.2f}%")
print(f"Hardest: {sorted_atts[-1][0]} ({sorted_atts[-1][1]['vocoder']}) — EER {sorted_atts[-1][1]['eer']:.2f}%")

os.makedirs(OUT, exist_ok=True)

with open(f'{OUT}/per_attack_wavlm.json', 'w') as f:
    json.dump(results, f, indent=2)

with open(f'{OUT}/per_attack_wavlm.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['attack','vocoder','n_fake','eer','mindcf','auc'])
    for att, m in results.items():
        w.writerow([att, m['vocoder'], m['n_fake'], m['eer'], m['mindcf'], m['auc']])

rows = []
for att, m in sorted(results.items()):
    rows.append(
        f"  {att} & {m['vocoder']} & {m['n_fake']} & "
        f"{m['eer']:.2f} & {m['mindcf']:.4f} & {m['auc']:.4f} \\\\"
    )

latex = (
    "\\begin{table}[t]\n"
    "\\centering\n"
    "\\caption{Per-Attack EER and minDCF: WavLM-base-plus Champion Model "
    "on ASVspoof 2019 LA Evaluation Partition}\n"
    "\\label{tab:per_attack}\n"
    "\\begin{tabular}{llrrrr}\n"
    "\\toprule\n"
    "Attack & Vocoder Type & $N_{\\text{fake}}$ & EER (\\%) & minDCF & AUC \\\\\n"
    "\\midrule\n"
    + "\n".join(rows) + "\n"
    "\\bottomrule\n"
    "\\end{tabular}\n"
    "\\end{table}"
)

with open(f'{OUT}/per_attack_wavlm.tex', 'w') as f:
    f.write(latex)

print(f"\nSaved: {OUT}/per_attack_wavlm.json / .csv / .tex")
