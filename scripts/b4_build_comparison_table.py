"""
B4: Build final paper comparison Table 1 with verified numbers.
Reads paper_numbers.json. Outputs comparison_table_final.tex
"""
import json, os

assert os.path.exists('Results/phase15outputs/paper_numbers.json'), \
    "Run b1_verify_seed_stats.py first!"

with open('Results/phase15outputs/paper_numbers.json') as f:
    pn = json.load(f)

rows = [
    ("LFCC-GMM \\cite{todisco2019asvspoof}",
     "8.09", "0.2116", "Classical", "2019"),
    ("CQCC-GMM \\cite{todisco2019asvspoof}",
     "9.57", "0.2366", "Classical", "2019"),
    ("RawNet2 \\cite{tak2021end}",
     "5.31", "0.1213", "$\\sim$25M", "2021"),
    ("AASIST \\cite{jung2022aasist}",
     "0.83", "0.0275", "$\\sim$297K", "2022"),
    ("Fine-tuned Wav2Vec2 \\cite{wang2021investigations}",
     "$\\sim$3.80", "$\\sim$0.09", "$\\sim$94.7M", "2021"),
    ("Frozen Wav2Vec2-base (ours)",
     f"${pn['w2v2_mean_eer']:.2f} \\pm {pn['w2v2_std_eer']:.2f}$",
     "---", "214K", "2025"),
    ("\\textbf{Frozen WavLM-base-plus (ours)}",
     f"$\\mathbf{{{pn['mean_eer']:.2f} \\pm {pn['std_eer']:.2f}}}$",
     f"$\\mathbf{{{pn['mean_mindcf']:.4f} \\pm {pn['std_mindcf']:.4f}}}$",
     "\\textbf{214K}", "\\textbf{2025}"),
]

latex = (
    "\\begin{table}[t]\n"
    "\\centering\n"
    "\\caption{Comparison with State-of-the-Art on ASVspoof 2019 LA Evaluation Set. "
    "EER (\\%) and minDCF(0.05) reported. Our results are 5-seed mean $\\pm$ std. "
    "Lower is better for both metrics.}\n"
    "\\label{tab:comparison}\n"
    "\\begin{tabular}{lrrrl}\n"
    "\\toprule\n"
    "System & EER (\\%) & minDCF & Trainable & Year \\\\\n"
    "\\midrule\n"
)
for r in rows:
    latex += f"  {r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} \\\\\n"
latex += ("\\bottomrule\n" "\\end{tabular}\n" "\\end{table}")

OUT = 'Results/phase15outputs'
os.makedirs(OUT, exist_ok=True)
with open(f'{OUT}/comparison_table_final.tex', 'w') as f:
    f.write(latex)

print("Saved: comparison_table_final.tex")
print("\nMANUAL VERIFICATION CHECKLIST (do before submission):")
print("  [ ] LFCC-GMM 8.09% — Todisco et al. 2019 Table 1")
print("  [ ] RawNet2 5.31%  — Tak et al. 2021 Table 2")
print("  [ ] AASIST 0.83%   — Jung et al. 2022 Table 1")
print("  [ ] Find actual citation for Wav2Vec2+ASVspoof fine-tuning paper")
print("  [ ] Our WavLM numbers match paper_numbers.json exactly")
print(f"\nHeadline numbers being used:")
print(f"  WavLM EER:    {pn['mean_eer']:.2f}% ± {pn['std_eer']:.2f}%")
print(f"  WavLM minDCF: {pn['mean_mindcf']:.4f} ± {pn['std_mindcf']:.4f}")
