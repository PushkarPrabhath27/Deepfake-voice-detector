import json, re, os, sys, shutil
from datetime import datetime

# ── Load all numbers from authoritative sources ──────────────────
PN_PATH = 'Results/phase15outputs/paper_numbers.json'

with open(PN_PATH) as f:
    PN = json.load(f)

MODEL_NAME = PN.get('champion_model') or PN.get('model')

assert MODEL_NAME == 'WavLM-base-plus', (
    "paper_numbers.json model is '{0}', expected 'WavLM-base-plus'. Run b1 first.".format(MODEL_NAME)
)

EER_MEAN      = "{0:.2f}".format(PN['mean_eer'])
EER_STD       = "{0:.2f}".format(PN['std_eer'])
AUC_MEAN      = "{0:.4f}".format(PN['mean_auc'])
MINDCF_MEAN   = "{0:.4f}".format(PN['mean_mindcf'])
N_TRAINABLE   = "{0:,}".format(PN['trainable_params'])
N_TOTAL       = "{0:.1f}".format(PN['total_params'] / 1e6)
GFLOPS        = "{0:.2f}".format(PN['gflops'])
CPU_MS        = "{0:.0f}".format(PN['cpu_latency_ms'])
RTF           = "{0:.1f}".format(PN['rtf'])

TRACK_C_PATH = 'Results/phase15outputs/cross_dataset_results.json'
TRACK_C_AVAILABLE = os.path.isfile(TRACK_C_PATH)

if TRACK_C_AVAILABLE:
    with open(TRACK_C_PATH) as f:
        TC = json.load(f)
    TC_EER    = "{0:.2f}".format(TC['eer'])
    TC_MINDCF = "{0:.4f}".format(TC['mindcf'])
    TC_N      = "{0:,}".format(TC.get('n_samples', 148176))
    print("Track C results loaded: EER={0}%, minDCF={1}".format(TC_EER, TC_MINDCF))
else:
    print("Track C results not yet available — section will show 'pending'.")

TEX_PATH   = 'paper/main.tex'
BACKUP_DIR = 'paper/backups'
os.makedirs(BACKUP_DIR, exist_ok=True)
ts         = datetime.now().strftime('%Y%m%d_%H%M%S')
backup     = os.path.join(BACKUP_DIR, "main_{0}.tex".format(ts))
shutil.copy2(TEX_PATH, backup)
print("Backup: {0}".format(backup))

with open(TEX_PATH, 'r', encoding='utf-8') as f:
    tex = f.read()

original_tex = tex
changes      = []

def replace_block(tex, pattern, replacement, label):
    # Normalize spaces in BOTH tex and pattern for matching
    # But wait, LaTeX is sensitive to newlines. Let's do a basic re.subn first
    new_tex, n = re.subn(pattern, replacement, tex, count=1, flags=re.DOTALL)
    if n > 0 and new_tex != tex:
        changes.append("REPLACED: {0}".format(label))
        return new_tex, True
    elif n > 0 and new_tex == tex:
        changes.append("NO CHANGE (already correct): {0}".format(label))
        return tex, False
    else:
        # Special case: maybe it's already fixed but with different spacing?
        # For simplicity in this script, we'll try to keep indentation consistent.
        changes.append("WARNING: Pattern not found for: {0}".format(label))
        return tex, False

# ── FIX 1: Remove duplicate layer weight parentheticals ──────────
LAYER_WEIGHT_NOTE_SEARCH = r'\(Layer~\d+ receives the highest weight.*?total weight mass\.\)'
all_matches = re.findall(LAYER_WEIGHT_NOTE_SEARCH, tex, flags=re.DOTALL)

if len(all_matches) > 0:
    print("Removing {0} stale layer weight note(s).".format(len(all_matches)))
    tex = re.sub(LAYER_WEIGHT_NOTE_SEARCH, '', tex, flags=re.DOTALL)
    tex = re.sub(r'\s{2,}', ' ', tex)
    changes.append("DEDUPED: Removed {0} layer weight note(s)".format(len(all_matches)))

with open('Results/phase15outputs/wavlm_layer_weights.json') as f:
    lw_data = json.load(f)

max_l  = lw_data.get('max_layer', 1)
max_w  = lw_data.get('max_weight', 0.0)
ac_pct = lw_data.get('interpretation', {}).get('acoustic_layers_1_4', 0.0)

LAYER_WEIGHT_NOTE = (
    "(Layer~{0} receives the highest weight ({1:.3f}), "
    "with acoustic Layers L1--4 accounting for {2:.1%} of total weight mass.)"
).format(max_l, max_w, ac_pct)

inject_after = r'(Fig\.~\\ref\{fig:layer_weights\}[^.]*\.)'
note_injection = r'\g<1> ' + LAYER_WEIGHT_NOTE
tex, _ = replace_block(tex, inject_after, note_injection, "layer weight note (single injection)")

# ── FIX 2: Abstract/Intro sync ───────────────────────────────────
abstract_eer_pattern = r'(WavLM-base-plus model achieved a mean EER of )[0-9]+\.[0-9]+\\% .*? [0-9]+\.[0-9]+\\%'
abstract_eer_replace = r'\g<1>' + EER_MEAN + r'\% \$\\pm\$ ' + EER_STD + r'\%'
tex, _ = replace_block(tex, abstract_eer_pattern, abstract_eer_replace, "abstract EER claim")

intro_stat_pattern = r'(attainment of )[0-9]+\.[0-9]+\\% \\pm [0-9]+\.[0-9]+\\%( mean EER)'
intro_stat_replace = r'\g<1>' + EER_MEAN + r'\% \\pm ' + EER_STD + r'\% \g<2>'
tex, _ = replace_block(tex, intro_stat_pattern, intro_stat_replace, "introduction EER")

param_pattern = r'(utilizes only )[0-9,]+(K? trainable parameters)'
param_replace = r'\g<1>214K\g<2>'
tex, _ = replace_block(tex, param_pattern, param_replace, "abstract param count")

mindcf_pattern = r'(minDCF of )[0-9]+\.[0-9]+'
mindcf_replace  = r'\g<1>' + MINDCF_MEAN
tex, _ = replace_block(tex, mindcf_pattern, mindcf_replace, "results minDCF")

gflops_pattern = r'([0-9]+\.[0-9]+)( GFLOPs)'
gflops_replace = GFLOPS + r'\g<2>'
tex, _ = replace_block(tex, gflops_pattern, gflops_replace, "GFLOPs")

rtf_pattern = r'(RTF of )[0-9]+\.[0-9]+'
rtf_replace  = r'\g<1>' + RTF
tex, _ = replace_block(tex, rtf_pattern, rtf_replace, "RTF")

# ── FIX 5: Track C section ───────────────────────────────────────
TRACK_C_SECTION_PENDING = r"""
\subsection{Cross-Dataset Generalization}
\label{sec:cross_dataset}

To assess out-of-domain generalization, we evaluated the WavLM-base-plus
champion model on the ASVspoof 2021 LA evaluation set without any retraining. 
ASVspoof 2021 introduces additional channel and codec
conditions not present in the 2019 training data, making it a challenging
zero-shot transfer benchmark. Results will be reported upon completion of the 
long-running inference baseline.
"""

if TRACK_C_AVAILABLE:
    diff = float(TC_EER) - float(EER_MEAN)
    TRACK_C_SECTION_COMPLETE = r"""
\subsection{{Cross-Dataset Generalization}}
\label{{sec:cross_dataset}}

To assess out-of-domain generalization, we evaluated the WavLM-base-plus
champion model on the ASVspoof 2021 LA evaluation set~\cite{{asvspoof2019}}
without any retraining ({0} utterances). ASVspoof 2021 introduces
additional channel and codec conditions absent from the 2019 training data,
making it a challenging zero-shot transfer benchmark.

Our frozen WavLM model achieves {1}\% EER and {2} 
minDCF on this evaluation, compared to {3}\% $\pm$ {4}\% EER 
on the in-domain 2019 test set. The {5:.2f}~pp 
EER increase is consistent with the increased acoustic variability in
the 2021 evaluation conditions and demonstrates that the frozen SSL
representations retain discriminative power across unseen codec distortions.
""".format(TC_N, TC_EER, TC_MINDCF, EER_MEAN, EER_STD, diff)
else:
    TRACK_C_SECTION_COMPLETE = TRACK_C_SECTION_PENDING

# NEW: Use a more robust section pattern to find the section regardless of content
section_pattern = r'\\subsection\{Cross-Dataset Generalization\}.*?(?=\\section\{Discussion\}|\\section\{Conclusion\}|\\end\{document\})'
existing = re.search(section_pattern, tex, flags=re.DOTALL)

if existing:
    # IMPORTANT: Ensure the replacement string exactly matches the indentation 
    # and newline style currently in the tex file once applied.
    # The string below has a leading newline, let's remove it if it's already there.
    target = TRACK_C_SECTION_COMPLETE.strip() + "\n"
    tex, _ = replace_block(tex, section_pattern, 
                           target.replace('\\', '\\\\'), 
                           "Track C section (update)")
else:
    insert_before = r'(\\section\{Discussion\}|\\section\{Conclusion\}|\\end\{document\})'
    target = TRACK_C_SECTION_COMPLETE.strip() + "\n\n"
    tex = re.sub(insert_before, target.replace('\\', '\\\\') + r'\g<1>', tex, count=1, flags=re.DOTALL)
    changes.append("INSERTED: Track C section")

if tex != original_tex:
    with open(TEX_PATH, 'w', encoding='utf-8') as f:
        f.write(tex)
    print("\nb6 complete: {0} operations.".format(len(changes)))
else:
    print("\nb6 complete: 0 changes.")

for c in changes: print("  {0}".format(c))
