"""
B7: Compile the paper with pdflatex.
Runs 4 passes (LaTeX → BibTeX → LaTeX → LaTeX) for full resolution.
Reports all LaTeX errors and warns about common problems.
"""
import subprocess, os, re, sys

PAPER_DIR  = 'paper'
PAPER_FILE = 'paper/main.tex'
BIB_FILE   = 'paper/references.bib'
PDF_OUT    = 'paper/main.pdf'

assert os.path.exists(PAPER_FILE), f"Missing: {PAPER_FILE}"


def run_pdflatex(label):
    result = subprocess.run(
        ['pdflatex', '-interaction=nonstopmode',
         f'-output-directory={PAPER_DIR}', PAPER_FILE],
        capture_output=True, text=True, cwd='.'
    )

    stdout = result.stdout + result.stderr
    errors   = [l for l in stdout.split('\n') if l.strip().startswith('!')]
    undef    = [l for l in stdout.split('\n')
                if 'undefined' in l.lower() and ('warning' in l.lower() or 'reference' in l.lower())]
    missing  = [l for l in stdout.split('\n') if "No file" in l or "not found" in l.lower()]

    print(f"\n── [{label}] ──────────────────────────────────")
    print(f"  Exit code: {result.returncode}")
    if errors:
        print(f"  ERRORS ({len(errors)}):")
        for e in errors[:10]:
            print(f"    {e}")
        print("  ── Common fixes ──")
        print("    '! Undefined control sequence' → add \\usepackage{} for the command")
        print("    '! Missing $ inserted'         → math mode error in table/equation")
        print("    '! File ... not found'          → check \\includegraphics paths")
        print("    '! Package ... not found'       → install LaTeX package")
    else:
        print("  No LaTeX errors.")

    if undef:
        print(f"  Undefined refs/citations (fix with BibTeX + recompile):")
        for u in undef[:5]:
            print(f"    {u}")

    return len(errors) == 0, errors


def run_bibtex():
    if not os.path.exists(BIB_FILE):
        print("  SKIP BibTeX: references.bib not found. Run b5_build_bibliography.py")
        return False
    result = subprocess.run(['bibtex', 'main'],
                            capture_output=True, text=True, cwd=PAPER_DIR)
    print(f"\n── [BibTeX] ──────────────────────────────────")
    print(f"  Exit code: {result.returncode}")
    errs = [l for l in (result.stdout + result.stderr).split('\n') if l.strip()]
    for l in errs[:10]:
        print(f"  {l}")
    return result.returncode == 0


# Check if pdflatex is installed
try:
    test = subprocess.run(['pdflatex', '--version'], capture_output=True, text=True)
    print(f"pdflatex found: {test.stdout.split(chr(10))[0]}")
except FileNotFoundError:
    print("ERROR: pdflatex NOT installed on this system.")
    print("Options:")
    print("  1. Install MiKTeX (Windows): https://miktex.org/download")
    print("  2. Install TeX Live: https://www.tug.org/texlive/")
    print("  3. Upload paper/ folder to https://overleaf.com (recommended rapid option)")
    print("\nONCE LaTeX IS INSTALLED, re-run this script.")
    sys.exit(0)

print("\nPass 1: Initial compilation")
ok, errors = run_pdflatex("Pass 1")

if ok:
    bib_ok = run_bibtex()

    print("\nPass 2: After BibTeX")
    ok2, _ = run_pdflatex("Pass 2")

    print("\nPass 3: Final cross-reference resolution")
    ok3, _ = run_pdflatex("Pass 3")

    if not bib_ok:
        print("\nPass 4: Extra pass (BibTeX had issues)")
        run_pdflatex("Pass 4")
else:
    print("\nSkipping BibTeX and further passes — fix LaTeX errors first.")

# Verify PDF output
print("\n── RESULT ─────────────────────────────────────")
if os.path.exists(PDF_OUT):
    size_kb = os.path.getsize(PDF_OUT) / 1e3
    print(f"SUCCESS: {PDF_OUT} ({size_kb:.0f} KB)")

    log_path = 'paper/main.log'
    if os.path.exists(log_path):
        with open(log_path) as f:
            log = f.read()
        pages = re.findall(r'Output written.*?(\d+) page', log)
        if pages:
            n_pages = int(pages[-1])
            print(f"Pages: {n_pages}")
            if n_pages < 4:
                print("WARNING: Paper is very short (<4 pages). Check sections compiled.")
            elif n_pages > 8:
                print(f"WARNING: Paper is {n_pages} pages. "
                      "INTERSPEECH limit is 5 pages + references.")
else:
    print(f"FAIL: {PDF_OUT} not created.")
    print("Fix all LaTeX errors above and re-run.")
    print("Alternative: Upload paper/ to Overleaf.com")
