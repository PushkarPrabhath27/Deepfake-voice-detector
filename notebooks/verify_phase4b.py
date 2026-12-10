import json

nb = json.load(open('notebooks/kaggle_phase4b_eer_weighted.ipynb'))
cells = nb['cells']
print(f'Total cells: {len(cells)}')
for i, c in enumerate(cells):
    print(f'  [{i}] {c["cell_type"]:8} | {len(c["source"].splitlines())} lines')

src = ' '.join(c['source'] for c in cells if c['cell_type'] == 'code')

checks = [
    ('EER_WEIGHTS_BY_IDX',   'Novel: EER-proportional weights table'),
    ('GUARD_THRESHOLD',       'Novel: G711a guard threshold'),
    ('SOFT_TARGET',           'Novel: Soft codec sampler'),
    ('binary_cross_entropy',  'Correct loss (not BCEWithLogits)'),
    ('weight=sample_w',       'Per-sample EER weighting applied'),
    ('g711a_eer',             'G711a guard computed per epoch'),
    ('phase4b_model.pt',      'Correct save file name'),
    ('codec_loss_weight',     'Dynamic codec loss adjustment'),
    ('training history',      'History tracking'),
    ('hist_df',               'Training history plot'),
]

print('\nKey checks:')
for pattern, label in checks:
    found = pattern.lower() in src.lower()
    status = 'OK' if found else 'MISSING!'
    print(f'  [{status:7}] {label}')
