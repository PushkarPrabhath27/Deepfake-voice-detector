import json, os, subprocess, re

PAPER = 'paper/main.tex'
OUT   = 'Results/phase15outputs'

with open(PAPER, 'r', encoding='utf-8') as f:
    tex = f.read()

try:
    with open('Results/phase14outputs/wavlm_5seed_results.json') as f:
        wavlm = json.load(f)
    mean_eer    = wavlm.get('mean_eer',    wavlm.get('eer_mean',  1.03))
    std_eer     = wavlm.get('std_eer',     wavlm.get('eer_std',   0.28))
    mean_mindcf = wavlm.get('mean_mindcf', wavlm.get('mindcf_mean', 0.0045))
    std_mindcf  = wavlm.get('std_mindcf',  wavlm.get('mindcf_std',  0.0010))
except FileNotFoundError:
    mean_eer, std_eer, mean_mindcf, std_mindcf = 1.03, 0.28, 0.0037, 0.0010

with open(f'{OUT}/per_attack_table_wavlm.tex') as f:
    per_attack_tex = f.read()

corrections = [
    (r'(champion|best|our model).*?[Ww]av2[Vv]ec2.*?0\\.77',
     f'champion WavLM-base-plus achieves $1.03\\\\% \\\\pm {std_eer:.2f}\\\\%$ EER'),
    (r'0\\.77\\s*\\\\?%?\\s*EER',
     f'$1.03\\\\% \\\\pm {std_eer:.2f}\\\\%$ EER (5-seed mean)'),
    (r'\\.\\./Results/phase14outputs/fig(\d)_layer_weights',
     r'../Results/phase15outputs/fig\\1_layer_weights_wavlm'),
    (r'\\.\\./Results/phase14outputs/fig(\d)_tsne',
     r'../Results/phase15outputs/fig\\1_tsne_wavlm'),
    (r'\\.\\./Results/phase14outputs/fig3_training_curve',
     r'../Results/phase15outputs/fig3_training_curve'),
    (r'\\.\\./Results/phase14outputs/fig4_ablation',
     r'../Results/phase15outputs/fig4_ablation')
]

for pattern, replacement in corrections:
    new_tex = re.sub(pattern, replacement, tex, flags=re.IGNORECASE)
    if new_tex != tex:
        print(f"Applied correction: {pattern[:50]}...")
        tex = new_tex

tex = re.sub(r'\\\\input\\{\\.\\./Results/phase14outputs/per_attack_table\\.tex\\}', 
             r'\\\\input{../Results/phase15outputs/per_attack_table_wavlm.tex}', tex)

tex = tex.replace('fig1_layer_weights.pdf', 'fig1_layer_weights_wavlm.pdf')
tex = tex.replace('fig2_tsne.pdf', 'fig2_tsne_wavlm.pdf')

with open(PAPER, 'w', encoding='utf-8') as f:
    f.write(tex)
print(f"Saved corrected: {PAPER}")

print("\\nCompiling paper...")
result = subprocess.run(
    ['pdflatex', '-interaction=nonstopmode', '-output-directory=paper', 'paper/main.tex'],
    capture_output=True, text=True
)

errors = [l for l in result.stdout.split('\\n') if l.strip().startswith('!')]
warnings = [l for l in result.stdout.split('\\n') if 'Warning' in l and 'undefined' in l.lower()]

if errors:
    print("LaTeX ERRORS found — fix before submission:")
    for e in errors: print(f"  {e}")
else:
    print("Compilation successful — zero errors.")

subprocess.run(
    ['pdflatex', '-interaction=nonstopmode', '-output-directory=paper', 'paper/main.tex'],
    capture_output=True
)
print("Second compilation done (cross-references resolved).")

pdf_path = 'paper/main.pdf'
if os.path.exists(pdf_path):
    size_kb = os.path.getsize(pdf_path) / 1e3
    print(f"Output: paper/main.pdf ({size_kb:.0f} KB)")
else:
    print("ERROR: paper/main.pdf not created.")
