"""
Step 1: Audit the val vs test data split
Identifies TTS system, codec, and speaker distributions to diagnose the distribution gap.
"""
import json
from collections import Counter

with open(r'Results\phase1outputs\val.json') as f:
    val = json.load(f)
with open(r'Results\phase1outputs\test.json') as f:
    test = json.load(f)
with open(r'Results\phase1outputs\train.json') as f:
    train = json.load(f)

print(f'Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}')
print(f'Train fake: {sum(1 for x in train if x["label"]==1):,}')
print(f'Val   fake: {sum(1 for x in val if x["label"]==1):,}')
print(f'Test  fake: {sum(1 for x in test if x["label"]==1):,}')

print()
print('=== ALL KEYS in val[0] ===')
print(list(val[0].keys()))

print()
print('=== Sample val real item ===')
print(json.dumps(next(x for x in val if x['label']==0), indent=2))
print('=== Sample val fake item ===')
print(json.dumps(next(x for x in val if x['label']==1), indent=2))
print('=== Sample test fake item ===')
print(json.dumps(next(x for x in test if x['label']==1), indent=2))

# Codec distribution
print()
print('=== CODEC DISTRIBUTION ===')
for split_name, split in [('train', train), ('val', val), ('test', test)]:
    c = Counter(x.get('codec', x.get('codec_id', 'MISSING')) for x in split)
    print(f'{split_name}: {dict(c.most_common())}')

# Speaker distribution for fakes
print()
print('=== SPEAKER/TTS DISTRIBUTION (FAKES ONLY) ===')
for split_name, split in [('val', val), ('test', test)]:
    fakes = [x for x in split if x['label'] == 1]
    # Try different key names
    for key in ['speaker_id', 'tts_system', 'speaker', 'source', 'system']:
        if fakes and key in fakes[0]:
            c = Counter(x[key] for x in fakes)
            print(f'{split_name} [{key}]: {dict(c.most_common(10))}')
            break
    else:
        print(f'{split_name}: no TTS/speaker key found - keys are {list(fakes[0].keys())}')

# File path analysis - look for patterns in spec_path
print()
print('=== SPEC PATH PATTERN ANALYSIS ===')
for split_name, split in [('val', val), ('test', test)]:
    fakes = [x for x in split if x['label'] == 1]
    paths = [x.get('spec_path', x.get('audio_path', '')) for x in fakes[:5]]
    print(f'{split_name} fake paths:')
    for p in paths:
        print(f'  {p}')
