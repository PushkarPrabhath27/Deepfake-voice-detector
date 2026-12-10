"""
Step 1b: Attack type distribution + Step 2: Stratified Re-split
================================================================
This script:
  1. Diagnoses which TTS attack types are in each split
  2. Pools all data and re-splits 70/15/15 stratified by (label, attack_type, codec_label)
  3. Saves new train/val/test manifests
  4. Verifies the split with basic stats

The original split maps to ASVspoof2019 official partitions:
  val  = DEV  split (attacks A01-A10 speakers asv_LA_007x)
  test = EVAL split (attacks A07-A19 speakers asv_LA_0004-0047)
These have different attack systems by design -> the KS gap.

Fix: pool + re-split stratified by attack_type so every split
has the same TTS system mix.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent
PHASE1   = ROOT / "Results" / "phase1outputs"
OUT_DIR  = ROOT / "Results" / "phase9outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED     = 42
random.seed(SEED)

# ── Load splits ────────────────────────────────────────────────────────────────
with open(PHASE1 / "train.json") as f: train = json.load(f)
with open(PHASE1 / "val.json")   as f: val   = json.load(f)
with open(PHASE1 / "test.json")  as f: test  = json.load(f)

all_data = train + val + test
print(f"Total pooled: {len(all_data):,} samples")
print(f"  Original train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
print()

# ── Step 1b: Attack type distribution ─────────────────────────────────────────
print("=" * 70)
print("ATTACK TYPE (TTS SYSTEM) DISTRIBUTION PER SPLIT")
print("=" * 70)
for split_name, split in [("train", train), ("val", val), ("test", test)]:
    fakes  = [x for x in split if x["label"] == 1]
    bonaf  = [x for x in split if x["label"] == 0]
    attacks = Counter(x["attack_type"] for x in fakes)
    print(f"\n{split_name.upper()} FAKES ({len(fakes):,}):")
    for atk, cnt in sorted(attacks.items()):
        print(f"  {atk:10s}: {cnt:6,}")

# Find attacks ONLY in test, not in val
val_attacks  = set(x["attack_type"] for x in val  if x["label"] == 1)
test_attacks = set(x["attack_type"] for x in test if x["label"] == 1)
train_attacks= set(x["attack_type"] for x in train if x["label"] == 1)

print()
print("=" * 70)
print("MISMATCH ANALYSIS")
print("=" * 70)
print(f"  Val attacks:    {sorted(val_attacks)}")
print(f"  Test attacks:   {sorted(test_attacks)}")
print(f"  Train attacks:  {sorted(train_attacks)}")
print(f"  In TEST but NOT in VAL:  {sorted(test_attacks - val_attacks)}")
print(f"  In VAL  but NOT in TEST: {sorted(val_attacks - test_attacks)}")
print(f"  In TEST but NOT in TRAIN:{sorted(test_attacks - train_attacks)}")

# ── Step 2: Stratified re-split ────────────────────────────────────────────────
print()
print("=" * 70)
print("STRATIFIED RE-SPLIT (70/15/15 by attack_type + codec_label + label)")
print("=" * 70)

# Build stratification buckets: key = (label, attack_type, codec_label)
buckets = defaultdict(list)
for i, item in enumerate(all_data):
    key = (
        item["label"],
        item["attack_type"],
        item.get("codec_label", 0),
    )
    buckets[key].append(i)

print(f"  Stratification buckets: {len(buckets)}")
for key, indices in sorted(buckets.items())[:10]:
    print(f"    {key}: {len(indices):,} samples")

new_train_idx, new_val_idx, new_test_idx = [], [], []
for key, indices in buckets.items():
    random.shuffle(indices)
    n = len(indices)
    n_test = max(1, round(n * 0.15))
    n_val  = max(1, round(n * 0.15))
    n_test = min(n_test, n)
    n_val  = min(n_val, n - n_test)
    new_test_idx  += indices[:n_test]
    new_val_idx   += indices[n_test:n_test + n_val]
    new_train_idx += indices[n_test + n_val:]

new_train = [all_data[i] for i in new_train_idx]
new_val   = [all_data[i] for i in new_val_idx]
new_test  = [all_data[i] for i in new_test_idx]

print()
print(f"New split sizes:")
print(f"  Train: {len(new_train):,} ({len(new_train)/len(all_data)*100:.1f}%)")
print(f"  Val:   {len(new_val):,}   ({len(new_val)/len(all_data)*100:.1f}%)")
print(f"  Test:  {len(new_test):,}  ({len(new_test)/len(all_data)*100:.1f}%)")

# ── Step 3: Verify attack type coverage ───────────────────────────────────────
print()
print("=" * 70)
print("VERIFICATION: Attack type coverage in new splits")
print("=" * 70)
new_val_attacks  = set(x["attack_type"] for x in new_val  if x["label"] == 1)
new_test_attacks = set(x["attack_type"] for x in new_test if x["label"] == 1)
all_attacks      = set(x["attack_type"] for x in all_data if x["label"] == 1)

print(f"  All attack types: {sorted(all_attacks)}")
print(f"  New val  attacks: {sorted(new_val_attacks)}")
print(f"  New test attacks: {sorted(new_test_attacks)}")
print(f"  Val  coverage: {len(new_val_attacks)}/{len(all_attacks)} ({len(new_val_attacks)/len(all_attacks)*100:.0f}%)")
print(f"  Test coverage: {len(new_test_attacks)}/{len(all_attacks)} ({len(new_test_attacks)/len(all_attacks)*100:.0f}%)")
missing_val  = all_attacks - new_val_attacks
missing_test = all_attacks - new_test_attacks
if missing_val:  print(f"  WARNING: Val  missing attacks: {sorted(missing_val)}")
if missing_test: print(f"  WARNING: Test missing attacks: {sorted(missing_test)}")
if not missing_val and not missing_test:
    print("  SUCCESS: All attack types present in both val and test!")

# ── Step 4: Save new manifests ─────────────────────────────────────────────────
with open(OUT_DIR / "train.json", "w") as f: json.dump(new_train, f)
with open(OUT_DIR / "val.json",   "w") as f: json.dump(new_val,   f)
with open(OUT_DIR / "test.json",  "w") as f: json.dump(new_test,  f)

print()
print(f"Saved new manifests to {OUT_DIR}")
print(f"  train.json: {len(new_train):,}")
print(f"  val.json:   {len(new_val):,}")
print(f"  test.json:  {len(new_test):,}")
print()
print("NEXT STEP: Upload new manifests to Kaggle and retrain Phase 7 from scratch.")
print("  Use same architecture (TransformerBranch x3) + BCE loss.")
print("  Checkpoint on val AUC. Expected EER < 8% with representative val.")
