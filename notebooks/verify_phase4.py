import json

nb = json.load(open(r'notebooks/kaggle_phase4_codec_fix.ipynb'))
cells = nb['cells']
print(f'Total cells: {len(cells)}')
for i, c in enumerate(cells):
    lines = len(c['source'].splitlines())
    print(f'  [{i}] {c["cell_type"]:8} | {lines} lines')

# Verify key code cells exist
code_cells = [c for c in cells if c['cell_type'] == 'code']
print(f'\nCode cells: {len(code_cells)}')

# Check for critical patterns
full_src = ' '.join(c['source'] for c in code_cells)
checks = [
    ('F.binary_cross_entropy',   'BCE fix'),
    ('prob_fused.clamp',         'Clamp fix'),
    ('WeightedRandomSampler',    'Balanced sampler'),
    ('CODEC_LOSS_WEIGHT = 3.0',  'Codec loss weight'),
    ('early stopping',           'Early stopping (lower)'),
    ('frozen_mods',              'Frozen branches'),
    ('phase4_model.pt',          'Save checkpoint'),
]
print('\nKey checks:')
for pattern, label in checks:
    found = pattern.lower() in full_src.lower()
    status = 'OK' if found else 'MISSING!'
    print(f'  [{status}] {label}')
