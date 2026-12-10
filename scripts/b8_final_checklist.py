"""
B8: Final submission checklist.
Every item must PASS before submission.
Reads all outputs from previous scripts.
"""
import os, json, re
import numpy as np

PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"
results = []

def chk(cond, name, detail="", warn=False):
    status = PASS if cond else (WARN if warn else FAIL)
    results.append((status, name, detail))
    line = f"{status}  {name}"
    if detail: line += f"  [{detail}]"
    print(line)
    return cond

OUT = 'Results/phase15outputs'
P14 = 'Results/phase14outputs'

print("=" * 70)
print("CIA-FG DEEPFAKE DETECTION — FINAL SUBMISSION CHECKLIST")
print("=" * 70)

# ── MODEL ARTIFACTS ───────────────────────────────────────────────
print("\n── MODEL ARTIFACTS ──────────────────────────────────────────────")
chk(os.path.exists(f'{OUT}/champion_wavlm_best.pt'), "WavLM champion checkpoint exists")
chk(os.path.exists(f'{OUT}/wavlm_scores.txt'), "WavLM inference scores file exists")
chk(os.path.exists(f'{OUT}/wavlm_layer_weights.json'), "WavLM layer weights JSON exists")
chk(os.path.exists(f'{OUT}/wavlm_tsne_data.json'), "WavLM t-SNE embeddings exist")

if os.path.exists(f'{OUT}/wavlm_scores.txt'):
    with open(f'{OUT}/wavlm_scores.txt') as f:
        lines = f.readlines()
    chk(len(lines) > 1000, "wavlm_scores.txt has 1000+ entries", f"{len(lines)} lines")
    try:
        scores_sample = [float(l.split()[1]) for l in lines[:200]]
        chk(all(0 <= s <= 1 for s in scores_sample),
            "Scores are in [0,1] range (sigmoid applied)")
    except Exception:
        chk(False, "Scores parseable from wavlm_scores.txt")

# ── STATISTICAL RESULTS ───────────────────────────────────────────
print("\n── STATISTICAL RESULTS ──────────────────────────────────────────")
if os.path.exists(f'{OUT}/paper_numbers.json'):
    with open(f'{OUT}/paper_numbers.json') as f:
        pn = json.load(f)
    chk(pn['mean_eer'] < 2.0, "WavLM mean EER < 2.0%", f"{pn['mean_eer']:.4f}%")
    chk(pn['std_eer'] < 0.5,  "WavLM EER std < 0.5%",  f"{pn['std_eer']:.4f}%")
    chk(pn['mean_auc'] > 0.998, "WavLM mean AUC > 0.998", f"{pn['mean_auc']:.4f}")
    chk(pn.get('mean_mindcf') is not None,
        "minDCF recorded", str(pn.get('mean_mindcf', 'N/A')))
    chk(pn.get('trainable_params', 0) < 300_000,
        "Trainable params < 300K (efficiency claim valid)",
        f"{pn.get('trainable_params', 0):,}")
else:
    chk(False, "paper_numbers.json exists")

# ── PER-ATTACK BREAKDOWN ──────────────────────────────────────────
print("\n── PER-ATTACK BREAKDOWN ─────────────────────────────────────────")
att_f = f'{OUT}/per_attack_wavlm.json'
if os.path.exists(att_f):
    with open(att_f) as f:
        att = json.load(f)
    n_attacks = len(att.keys())
    chk(n_attacks == 13, "Per-attack: all 13 entries (A07-A19)", f"found {n_attacks}")
    chk(os.path.exists(f'{OUT}/per_attack_wavlm.tex'), "Per-attack LaTeX table exists")
    all_eers = [v['eer'] for v in att.values()]
    chk(max(all_eers) < 25.0, "Per-attack EERs plausible", f"max={max(all_eers):.2f}%")
    chk(min(all_eers) >= 0.0, "Per-attack EERs non-negative", f"min={min(all_eers):.2f}%")
else:
    chk(False, "per_attack_wavlm.json exists")

# ── COMPARISON TABLE ──────────────────────────────────────────────
print("\n── COMPARISON TABLE ─────────────────────────────────────────────")
comp_f = f'{OUT}/comparison_table_final.tex'
if os.path.exists(comp_f):
    with open(comp_f) as f:
        comp = f.read()
    chk('WavLM' in comp, "Comparison table references WavLM")
    chk('AASIST' in comp, "Comparison table includes AASIST baseline")
    chk('RawNet2' in comp, "Comparison table includes RawNet2")
else:
    chk(False, "comparison_table_final.tex exists")

# ── PAPER FIGURES ─────────────────────────────────────────────────
print("\n── PAPER FIGURES ────────────────────────────────────────────────")
for fig, desc in [
    ('fig1_layer_weights_wavlm', 'Layer heatmap (WavLM)'),
    ('fig2_tsne_wavlm',          't-SNE visualization (WavLM)'),
    ('fig3_training_curve',      'Training dynamics'),
    ('fig4_ablation',            'Ablation bar chart'),
]:
    pdf_ok  = os.path.exists(f'{OUT}/{fig}.pdf')
    size_ok = pdf_ok and os.path.getsize(f'{OUT}/{fig}.pdf') > 2000
    chk(pdf_ok and size_ok, f"{fig}: PDF exists and non-empty",
        f"{os.path.getsize(f'{OUT}/{fig}.pdf') if pdf_ok else 0} bytes")

# ── PAPER CONTENT ─────────────────────────────────────────────────
print("\n── PAPER CONTENT ────────────────────────────────────────────────")
if os.path.exists('paper/main.tex'):
    with open('paper/main.tex') as f:
        tex = f.read()

    chk('WavLM' in tex or 'wavlm' in tex.lower(), "Paper mentions WavLM")
    chk('WavLM' in tex, "Paper declares WavLM as champion model")

    n_cite = len(re.findall(r'\\cite\{', tex))
    chk(n_cite >= 15, f"At least 15 citations", f"found {n_cite}")

    chk(r'\bibliography{' in tex, "Bibliography command present")
    chk(os.path.exists('paper/references.bib'), "references.bib file exists")

    if os.path.exists('paper/references.bib'):
        with open('paper/references.bib') as f:
            bib = f.read()
        n_refs = bib.count('@')
        chk(n_refs >= 15, f"Bibliography has 15+ entries", f"found {n_refs}")
        for req in ['baevski2020', 'chen2022wavlm', 'jung2022aasist',
                    'tak2021end', 'todisco2019']:
            chk(req in bib, f"Required citation present: {req}")

    chk('tab:per_attack' in tex, "Per-attack Table 2 referenced (\\label{tab:per_attack})")
    chk('tab:comparison' in tex, "Comparison Table 1 referenced (\\label{tab:comparison})")
    chk('fig1_layer_weights_wavlm' in tex, "Fig1 path → WavLM layer heatmap")
    chk('fig2_tsne_wavlm' in tex,          "Fig2 path → WavLM t-SNE")
    chk('minDCF' in tex or 'min-DCF' in tex, "minDCF metric stated in paper")
    chk('214K' in tex or '214,000' in tex or '214K trainable' in tex.lower(),
        "Trainable-parameter efficiency (214K) stated")

    # Warn if 0.77 appears as headline
    in_abstract = tex[:tex.find(r'\begin{IEEEkeywords}') if r'\begin{IEEEkeywords}' in tex else 500]
    chk('0.77' not in in_abstract, "0.77% NOT in abstract (correct champion headline)",
        warn=True)
else:
    chk(False, "paper/main.tex exists")

# ── COMPILED PDF ──────────────────────────────────────────────────
print("\n── COMPILED PDF ─────────────────────────────────────────────────")
pdf_ok = os.path.exists('paper/main.pdf')
chk(pdf_ok, "paper/main.pdf compiled and exists", warn=not pdf_ok)
if pdf_ok:
    size_kb = os.path.getsize('paper/main.pdf') / 1e3
    chk(size_kb > 200, "PDF size > 200KB (figures included)", f"{size_kb:.0f} KB")
    chk(size_kb < 10000, "PDF size < 10MB (not bloated)",      f"{size_kb:.0f} KB")

# ── CROSS-DATASET TEST (optional) ────────────────────────────────
print("\n── CROSS-DATASET TEST (OPTIONAL) ────────────────────────────────")
cross = os.path.exists(f'{OUT}/cross_dataset_results.json')
chk(cross, "ASVspoof 2021 cross-dataset results exist", warn=not cross)
if not cross:
    print("     → OPTIONAL but strongly recommended for INTERSPEECH 2026")
    print("     → Run gen_phase15_crossdataset.py on Kaggle")

# ── FINAL VERDICT ─────────────────────────────────────────────────
print("\n" + "=" * 70)
fails = [r for r in results if FAIL in r[0]]
warns = [r for r in results if WARN in r[0]]
passs = [r for r in results if PASS in r[0]]

print(f"RESULT: {len(passs)} PASS  |  {len(fails)} FAIL  |  {len(warns)} WARN")

if fails:
    print("\n🔴 FIX THESE BEFORE SUBMISSION:")
    for _, name, detail in fails:
        print(f"   → {name}" + (f"  ({detail})" if detail else ""))
elif warns:
    print("\n🟡 Optional items (paper is submittable without them):")
    for _, name, detail in warns:
        print(f"   → {name}" + (f"  ({detail})" if detail else ""))
    print("\n🟢 ALL MANDATORY CHECKS PASSED.")
    print("   Paper is SUBMISSION-READY for INTERSPEECH 2026.")
    print("   Next: Upload paper/ folder to https://overleaf.com → export PDF")
    print("   Deadline check: https://interspeech2026.org")
else:
    print("\n🟢 ALL CHECKS PASSED. SUBMISSION-READY.")
    print("   Upload paper/ to Overleaf.com")
    print("   Target: INTERSPEECH 2026 or ICASSP 2026")
