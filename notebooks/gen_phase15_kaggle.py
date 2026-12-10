import nbformat as nbf, os, textwrap

# Read cell source code from dedicated files to avoid escape issues
def read_src(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell(textwrap.dedent("""\
    # Phase 15: Extract WavLM Champion Data
    **Track A Kaggle Notebook — Full Implementation**

    This notebook:
    1. Verifies architecture matches Phase 13 (~214K trainable params)
    2. Finds or trains the WavLM champion model
    3. Runs full test-set inference (71k files)
    4. Extracts all required paper artifacts

    Download ALL files from /kaggle/working/phase15/ before closing session.
""")))

# Cell sources are stored in scripts/ to avoid escape conflicts
for src_file in [
    'notebooks/phase15_cell1_arch.py',
    'notebooks/phase15_cell2_find.py',
    'notebooks/phase15_cell3_load.py',
    'notebooks/phase15_cell4_infer.py',
    'notebooks/phase15_cell5_extract.py',
]:
    if os.path.exists(src_file):
        cells.append(nbf.v4.new_code_cell(read_src(src_file)))
    else:
        print(f"WARNING: {src_file} not found, skipping.")

nb.cells = cells

with open('notebooks/KAGGLE_PHASE15.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print("Generated: notebooks/KAGGLE_PHASE15.ipynb")