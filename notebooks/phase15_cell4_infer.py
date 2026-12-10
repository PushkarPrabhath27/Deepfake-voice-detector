print("Running full test-set inference...")
test_ds = WavDataset(test_items, fe, is_train=False)
test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

core_model = model.module if hasattr(model, 'module') else model
core_model.eval()

scores_all, utt_ids_all, labels_all, attacks_all = [], [], [], []

with torch.no_grad():
    for batch_x, batch_y, batch_ids, batch_attacks in test_ld:
        logits = core_model(batch_x.to(device))
        scores = torch.sigmoid(logits).cpu().numpy()
        scores_all.extend(scores.tolist())
        utt_ids_all.extend(batch_ids)
        labels_all.extend(batch_y.tolist())
        attacks_all.extend(batch_attacks)

scores_arr = np.array(scores_all)
labels_arr = np.array(labels_all)

print(f"Inference complete: {len(scores_all)} samples")
print(f"Score range: {scores_arr.min():.4f} to {scores_arr.max():.4f}")

fpr, tpr, _ = roc_curve(labels_arr, scores_arr, pos_label=1)
fnr  = 1 - tpr
eer  = float((fpr + fnr)[np.argmin(np.abs(fpr - fnr))] / 2 * 100)
auc  = float(roc_auc_score(labels_arr, scores_arr))
dcf  = fnr * 0.05 + fpr * 0.95
mindcf = float(dcf.min())

print(f"\nGlobal EER:    {eer:.4f}%  (expected ~1.03% for best checkpoint)")
print(f"Global AUC:    {auc:.6f}")
print(f"Global minDCF: {mindcf:.6f}")
if eer > 5.0:
    print("WARNING: EER > 5%. If fallback-trained (1 seed), this may differ from 5-seed mean.")
