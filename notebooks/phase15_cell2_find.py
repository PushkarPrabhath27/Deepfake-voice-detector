search_dirs = ['/kaggle/working', '/kaggle/input']
all_pts = []
for d in search_dirs:
    all_pts.extend(glob.glob(f'{d}/**/*.pt', recursive=True))

print(f"Found {len(all_pts)} .pt files:")
for p in sorted(all_pts):
    sz = os.path.getsize(p) / 1e6
    print(f"  {p}  ({sz:.1f} MB)")

wavlm_pts = [p for p in all_pts
             if any(x in p.lower() for x in ['wavlm', 'wlm'])]

WAVLM_CHECKPOINT = None
if wavlm_pts:
    WAVLM_CHECKPOINT = max(wavlm_pts, key=os.path.getsize)
    print(f"\nSelected WavLM checkpoint: {WAVLM_CHECKPOINT}")
elif all_pts:
    WAVLM_CHECKPOINT = max(all_pts, key=os.path.getsize)
    print(f"\nNo wavlm-named file. Using largest .pt: {WAVLM_CHECKPOINT}")
    print("WARNING: Verify this is actually the WavLM model after loading.")
else:
    print("\nNO CHECKPOINTS FOUND. Will run fallback training in next cell.")
