import pickle, os, json

pkl_path = r'Results\phase5outputs\codec_oracle.pkl'
thr_path = r'Results\phase5outputs\codec_thresholds.json'

size_mb = os.path.getsize(pkl_path) / 1e6
with open(pkl_path, 'rb') as f:
    bundle = pickle.load(f)

clf    = bundle['model']
name   = bundle['name']
scaler = bundle['scaler']

print(f'Oracle size     : {size_mb:.1f} MB')
print(f'Model name      : {name}')
print(f'Model type      : {type(clf).__name__}')
print(f'n_estimators    : {getattr(clf, "n_estimators", "N/A")}')
print(f'n_features_in   : {clf.n_features_in_}')
print(f'Scaler dims     : {scaler.mean_.shape}')
print(f'Classes         : {list(clf.classes_)}')

with open(thr_path) as f:
    thresholds = json.load(f)

print()
print('Thresholds:')
for k, v in thresholds.items():
    print(f'  {k:10s}: {v:.4f}')

print()
print('STATUS: ALL OK')
