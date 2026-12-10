import json

nb = json.load(open('notebooks/kaggle_phase5_codec_oracle.ipynb'))
cells = nb['cells']
print(f'Total cells: {len(cells)}')
for i, c in enumerate(cells):
    print(f'  [{i}] {c["cell_type"]:8} | {len(c["source"].splitlines())} lines')

src = ' '.join(c['source'] for c in cells if c['cell_type'] == 'code')

checks = [
    ('extract_oracle_features',   'Oracle feature extractor (Mel stats)'),
    ('freq_mean',                 'Frequency band means (codec fingerprint)'),
    ('kurtosis',                  'Statistical moments'),
    ('RandomForestClassifier',    'Random Forest oracle'),
    ('MLPClassifier',             'Neural net oracle'),
    ('predict_proba',             'Oracle confidence scoring'),
    ('StandardScaler',            'Feature normalization'),
    ('codec_thresholds',          'Per-codec threshold dict'),
    ('ORACLE_CONF_THRESHOLD',     'Confidence fallback gate'),
    ('codec_oracle.pkl',          'Oracle save artifact'),
    ('codec_thresholds.json',     'Threshold save artifact'),
    ('phase5_results.png',        'Results plot saved'),
    ('acc_composed',              'Composed system accuracy computed'),
    ('num_workers=0',             'DataLoader hang fix applied'),
]

print('\nChecks:')
for pattern, label in checks:
    found = pattern.lower() in src.lower()
    print(f'  [{"OK" if found else "MISSING!":7}] {label}')
