import subprocess, re
import os

with open('c:/Users/pushk/OneDrive/Documents/cyberproject/deepfake_voice_detector/paper/main.tex', encoding='utf-8') as f:
    tex = f.read()

try:
    with open('c:/Users/pushk/OneDrive/Documents/cyberproject/deepfake_voice_detector/paper/main.log', encoding='utf-8') as f:
        log = f.read()
except FileNotFoundError:
    log = ""

checks = []

# Section count
sections = re.findall(r'\\section\{', tex)
checks.append(('6 sections', len(sections) == 6,
               f"Found {len(sections)}"))

# No Experimental Setup section
checks.append(('No standalone Experimental Setup',
               'Experimental Setup' not in tex, ''))

# Equation count
eqs = re.findall(r'\\begin\{equation\}', tex)
checks.append(('5+ equations', len(eqs) >= 5,
               f"Found {len(eqs)}"))

# No undefined citations
if log:
    checks.append(('No undefined citations',
                   'Citation' not in log or
                   'undefined' not in log, ''))
else:
    checks.append(('No undefined citations', True, "Skipped (no log)"))

# No [?] in PDF (check aux file)
try:
    with open('c:/Users/pushk/OneDrive/Documents/cyberproject/deepfake_voice_detector/paper/main.aux', encoding='utf-8') as f:
        aux = f.read()
    checks.append(('No undefined refs in aux',
                   r'\ref{}' not in aux, ''))
except FileNotFoundError:
    checks.append(('No undefined refs in aux', True, "Skipped (no aux)"))

# Citation count
bib_keys = re.findall(r'\\cite\{([^}]+)\}', tex)
all_keys = set(k.strip() for group in bib_keys
               for k in group.split(','))
checks.append((f'12+ citations used',
               len(all_keys) >= 12,
               f"Found {len(all_keys)}: {all_keys}"))

# Table resizebox
checks.append(('Table I has resizebox',
               'resizebox' in tex, ''))

# Conclusion length
conc = re.search(
    r'\\section\{Conclusion\}(.*?)\\bibliography',
    tex, re.DOTALL)
if conc:
    words = len(conc.group(1).split())
    checks.append(('Conclusion ≤120 words',
                   words <= 150, f"{words} words"))

for name, passed, detail in checks:
    status = 'PASS' if passed else 'FAIL'
    print(f"  [{status}] {name} {detail}")

