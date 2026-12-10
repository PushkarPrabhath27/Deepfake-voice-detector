import json, os, sys

def verify_source_data():
    errors = []

    # Check paper_numbers.json exists and has correct model
    pn_path = 'Results/phase15outputs/paper_numbers.json'
    if not os.path.isfile(pn_path):
        errors.append(f"MISSING: {pn_path}")
    else:
        with open(pn_path) as f:
            pn = json.load(f)
        # Check for 'champion_model' or 'model' key as they seem to exist in different versions
        model_name = pn.get('champion_model') or pn.get('model')
        if model_name != 'WavLM-base-plus':
            errors.append(
                f"WRONG MODEL in paper_numbers.json: "
                f"got '{model_name}', need 'WavLM-base-plus'"
            )
        
        # Checking for existing keys in paper_numbers.json
        required_keys = ['mean_eer', 'std_eer', 'mean_auc', 'mean_mindcf',
                         'trainable_params', 'total_params',
                         'gflops', 'cpu_latency_ms', 'rtf']
        for k in required_keys:
            if k not in pn:
                errors.append(f"MISSING KEY in paper_numbers.json: '{k}'")
        
        if not errors:
            print(f"paper_numbers.json OK:")
            print(f"  model:    {model_name}")
            print(f"  EER:      {pn['mean_eer']}% +/- {pn['std_eer']}%")
            print(f"  AUC:      {pn['mean_auc']}")
            print(f"  minDCF:   {pn['mean_mindcf']}")
            print(f"  params:   {pn['trainable_params']:,} trainable")

    # Check comparison table exists
    ct_path = 'Results/phase15outputs/comparison_table_final.tex'
    if not os.path.isfile(ct_path):
        errors.append(f"MISSING: {ct_path}")
    else:
        with open(ct_path) as f:
            ct = f.read()
        # Must contain WavLM row
        if 'WavLM' not in ct:
            errors.append("comparison_table_final.tex has no WavLM row")
        else:
            print("comparison_table_final.tex: OK")

    # Check all 4 figures exist
    for fig in ['fig1_layer_weights_wavlm.pdf', 'fig2_tsne_wavlm.pdf',
                'fig3_training_curve.pdf', 'fig4_ablation.pdf']:
        fpath = f'Results/phase15outputs/{fig}'
        if not os.path.isfile(fpath):
            errors.append(f"MISSING figure: {fpath}")
        else:
            size = os.path.getsize(fpath)
            if size < 1000:
                errors.append(f"Figure too small (likely empty): {fpath}")
            else:
                print(f"Figure OK: {fig}")

    # Check references.bib exists
    bib_path = 'paper/references.bib'
    if not os.path.isfile(bib_path):
        errors.append(f"MISSING: {bib_path}")
    else:
        with open(bib_path) as f:
            bib = f.read()
        n_entries = bib.count('@')
        if n_entries < 15:
            errors.append(f"references.bib has only {n_entries} entries, need >= 15")
        else:
            print(f"references.bib: OK ({n_entries} entries)")

    if errors:
        print("\nFAILED — Fix these before proceeding:")
        for e in errors:
            print(f"  ERROR: {e}")
        sys.exit(1)
    else:
        print("\nAll source data verified. Safe to proceed to Step 1.")

if __name__ == "__main__":
    verify_source_data()
