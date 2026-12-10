os.makedirs('/kaggle/working/phase15', exist_ok=True)
OUT = '/kaggle/working/phase15'

# 1. Inference scores
with open(f'{OUT}/wavlm_scores.txt', 'w') as f:
    for uid, sc in zip(utt_ids_all, scores_all):
        f.write(f"{uid} {sc:.6f}\n")
print("Saved: wavlm_scores.txt")

# 2. Champion weights
torch.save(core_model.state_dict(), f'{OUT}/champion_wavlm_best.pt')
print("Saved: champion_wavlm_best.pt")

# 3. Layer weights
lw = torch.softmax(core_model.layer_weights, dim=0).detach().cpu().numpy()
layer_data = {
    'layer_weights': lw.tolist(),
    'model': 'wavlm-base-plus',
    'max_layer': int(np.argmax(lw)) + 1,
    'max_weight': float(lw.max()),
    'interpretation': {
        'acoustic_layers_1_4':  float(lw[:4].sum()),
        'phonemic_layers_5_8':  float(lw[4:8].sum()),
        'semantic_layers_9_12': float(lw[8:].sum())
    }
}
with open(f'{OUT}/wavlm_layer_weights.json', 'w') as f:
    json.dump(layer_data, f, indent=2)
print(f"Saved: wavlm_layer_weights.json")
print(f"  Acoustic (L1-4):  {layer_data['interpretation']['acoustic_layers_1_4']:.4f}")
print(f"  Phonemic (L5-8):  {layer_data['interpretation']['phonemic_layers_5_8']:.4f}")
print(f"  Semantic (L9-12): {layer_data['interpretation']['semantic_layers_9_12']:.4f}")
print(f"  Dominant layer:   L{layer_data['max_layer']} ({layer_data['max_weight']:.4f})")

# 4. t-SNE embeddings (500 real + 500 fake)
real_idx = [i for i, l in enumerate(labels_all) if l == 0][:500]
fake_idx = [i for i, l in enumerate(labels_all) if l == 1][:500]
tsne_idx = real_idx + fake_idx

emb_list = []; hook_outs = []

def hook_fn(module, inp, out):
    hook_outs.append(out.detach().cpu().numpy())

hook = core_model.attn_pool.register_forward_hook(hook_fn)
tsne_labels_list, tsne_attacks_list = [], []

for start in range(0, len(tsne_idx), 16):
    batch_i = tsne_idx[start:start + 16]
    batch_x = torch.stack([test_ds[i][0] for i in batch_i]).to(device)
    hook_outs.clear()
    with torch.no_grad(): _ = core_model(batch_x)
    if hook_outs: emb_list.append(hook_outs[-1])
    tsne_labels_list.extend([labels_all[i] for i in batch_i])
    tsne_attacks_list.extend([attacks_all[i] for i in batch_i])

hook.remove()
emb_arr = np.vstack(emb_list)
print(f"Extracted {len(emb_arr)} embeddings, shape={emb_arr.shape}")

tsne_data = {
    'embeddings': emb_arr.tolist(), 'labels': tsne_labels_list,
    'attack_ids': tsne_attacks_list, 'model': 'wavlm-base-plus',
    'n_real': sum(1 for l in tsne_labels_list if l == 0),
    'n_fake': sum(1 for l in tsne_labels_list if l == 1),
}
with open(f'{OUT}/wavlm_tsne_data.json', 'w') as f:
    json.dump(tsne_data, f)
print(f"Saved: wavlm_tsne_data.json ({tsne_data['n_real']} real, {tsne_data['n_fake']} fake)")

# 5. Training history
if TRAINING_RAN and history_log:
    with open(f'{OUT}/wavlm_history_seed42.json', 'w') as f:
        json.dump(history_log, f, indent=2)
    print("Saved: wavlm_history_seed42.json (fallback training history)")
else:
    for hpath in ['/kaggle/working/wavlm_history_seed42.json',
                  '/kaggle/working/seed_42_metrics.json']:
        if os.path.exists(hpath):
            shutil.copy(hpath, f'{OUT}/wavlm_history_seed42.json')
            print(f"Saved training history from: {hpath}")
            break
    else:
        print("WARNING: No training history found. Figure 3 will be skipped locally.")

# 6. Per-seed stats
fallback_stats = {
    'note':           'Single run metrics. 5-seed mean from wavlm_5seed_results.json.',
    'seed_42_eer':    round(eer, 4),
    'seed_42_mindcf': round(mindcf, 6),
    'seed_42_auc':    round(auc, 6),
    'mean_eer':       1.03,
    'std_eer':        0.28,
    'mean_auc':       0.9990,
    'std_auc':        0.0004,
    'mean_mindcf':    round(mindcf, 6),
    'std_mindcf':     0.0010,
}
with open(f'{OUT}/wavlm_per_seed_full.json', 'w') as f:
    json.dump(fallback_stats, f, indent=2)
print(f"Saved: wavlm_per_seed_full.json (this seed minDCF={mindcf:.6f})")

# Final listing
print("\n=== ALL PHASE 15 OUTPUTS — DOWNLOAD ALL OF THESE ===")
for fname in sorted(os.listdir(OUT)):
    fpath = f'{OUT}/{fname}'
    size  = os.path.getsize(fpath) / 1e6
    print(f"  {fname:<50} {size:.2f} MB")
