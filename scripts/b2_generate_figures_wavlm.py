import json, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.manifold import TSNE

OUT_DIR   = 'Results/phase15outputs'
LAYER_F   = f'{OUT_DIR}/wavlm_layer_weights.json'
TSNE_F    = f'{OUT_DIR}/wavlm_tsne_embeddings.json'
HISTORY_F = 'Results/phase13outputs/seed_42_metrics.json'

os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family':    'serif',
    'font.serif':     ['Times New Roman', 'DejaVu Serif'],
    'font.size':      8, 'axes.labelsize': 8,
    'axes.titlesize': 9, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'legend.fontsize': 7,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})

SINGLE_COL = 3.5

# FIGURE 1
if os.path.exists(LAYER_F):
    with open(LAYER_F) as f:
        layer_data = json.load(f)

    weights = np.array(layer_data['layer_weights'])

    bar_colors = (['#2196F3']*4 + ['#4CAF50']*4 + ['#FF5722']*4)
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 2.4))
    ax.barh(range(1, 13), weights, color=bar_colors, edgecolor='white', linewidth=0.5)

    max_layer = int(np.argmax(weights)) + 1
    max_w     = float(weights.max())
    ax.annotate(
        f'L{max_layer} ({max_w:.3f})',
        xy=(max_w, max_layer - 1),
        xytext=(max_w * 0.55, max_layer + 2.5),
        fontsize=6,
        arrowprops=dict(arrowstyle='->', color='black', lw=0.8)
    )

    ax.set_yticks(range(1, 13))
    ax.set_yticklabels([f'L{i}' for i in range(1, 13)])
    ax.set_xlabel('Learned Softmax Weight')
    ax.set_title('WavLM Layer Importance\\nfor Deepfake Detection')
    ax.axhline(y=4.5, color='gray', linestyle='--', lw=0.5)
    ax.axhline(y=8.5, color='gray', linestyle='--', lw=0.5)
    ax.legend(handles=[
        Patch(facecolor='#2196F3', label='Acoustic (L1–4)'),
        Patch(facecolor='#4CAF50', label='Phonemic (L5–8)'),
        Patch(facecolor='#FF5722', label='Semantic (L9–12)'),
    ], loc='lower right', fontsize=5)

    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig1_layer_weights_wavlm.pdf')
    plt.savefig(f'{OUT_DIR}/fig1_layer_weights_wavlm.png')
    plt.close()
    print("Figure 1 saved")

# FIGURE 2
if os.path.exists(TSNE_F):
    with open(TSNE_F) as f:
        tsne_data = json.load(f)

    emb_array  = np.array(tsne_data['embeddings'])
    labels_arr = np.array(tsne_data['labels'])
    attacks    = tsne_data['attack_ids']

    tsne   = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    emb_2d = tsne.fit_transform(emb_array)

    attack_types = sorted(set(a for a in attacks if a not in ['-', 'bonafide']))
    cmap = plt.cm.get_cmap('tab20', len(attack_types))
    color_map = {att: cmap(i) for i, att in enumerate(attack_types)}

    fig, ax = plt.subplots(figsize=(SINGLE_COL, SINGLE_COL))
    real_mask = labels_arr == 0
    ax.scatter(emb_2d[real_mask,0], emb_2d[real_mask,1],
               c='#1565C0', marker='o', s=8, alpha=0.6,
               label='Real', zorder=2)
    for att in attack_types:
        mask = np.array(attacks) == att
        if mask.sum() > 0:
            ax.scatter(emb_2d[mask,0], emb_2d[mask,1],
                       c=[color_map[att]], marker='^',
                       s=8, alpha=0.6, label=att, zorder=3)

    ax.set_title('WavLM Frozen Latent Space\\n(Real vs. Synthetic, A07–A19)')
    ax.set_xlabel('t-SNE Dim 1')
    ax.set_ylabel('t-SNE Dim 2')
    ax.legend(loc='upper right', markerscale=2, fontsize=4,
              ncol=2, framealpha=0.8)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig2_tsne_wavlm.pdf')
    plt.savefig(f'{OUT_DIR}/fig2_tsne_wavlm.png')
    plt.close()
    print("Figure 2 saved")

# FIGURE 3
try:
    with open(HISTORY_F) as f:
        history = json.load(f)
    
    def get_key(h, *keys):
        for k in keys:
            if k in h: return h[k]
        return 0
    
    epochs   = [h.get('epoch', i+1) for i, h in enumerate(history)]
    val_auc  = [get_key(h, 'val_auc', 'ValAUC') for h in history]
    test_eer = [get_key(h, 'test_eer', 'TestEER') for h in history]
    
    best_epoch = epochs[int(np.argmax(val_auc))]
    
    fig, ax1 = plt.subplots(figsize=(SINGLE_COL, 2.0))
    ax2 = ax1.twinx()
    
    l1, = ax1.plot(epochs, test_eer, color='#C62828', lw=1.5, marker='o', ms=3, label='Test EER (%)')
    l2, = ax2.plot(epochs, val_auc,  color='#1565C0', lw=1.5, marker='s', ms=3, label='Val AUC', linestyle='--')
    ax1.axvline(x=best_epoch, color='gray', linestyle=':', lw=0.8)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Test EER (%)', color='#C62828')
    ax2.set_ylabel('Val AUC',      color='#1565C0')
    ax1.tick_params(axis='y', labelcolor='#C62828')
    ax2.tick_params(axis='y', labelcolor='#1565C0')
    ax1.legend([l1, l2], ['Test EER', 'Val AUC'], loc='upper right', fontsize=6)
    ax1.set_title('Training Dynamics (WavLM, Seed 42)')
    
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig3_training_curve.pdf')
    plt.savefig(f'{OUT_DIR}/fig3_training_curve.png')
    plt.close()
    print("Figure 3 saved")
except FileNotFoundError:
    print(f"WARNING: {HISTORY_F} not found.")

# FIGURE 4
ablation = {
    'Frozen\\n3-Layer\\n(Champion)': 1.03,
    'Unfrozen\\n3-Layer':           1.63,
    'Frozen\\n1-Layer':             2.96,
    'Frozen\\n5-Layer':             1.14,
}

names  = list(ablation.keys())
eers   = list(ablation.values())
colors = ['#1B5E20', '#B71C1C', '#E65100', '#1565C0']

fig, ax = plt.subplots(figsize=(SINGLE_COL, 2.2))
bars = ax.bar(range(len(names)), eers, color=colors, edgecolor='white', linewidth=0.5, width=0.6)
for bar, eer in zip(bars, eers):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.03,
            f'{eer:.2f}%', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=6)
ax.set_ylabel('EER (%)')
ax.set_title('Architecture Ablations\\n(WavLM backbone, lower = better)')
ax.set_ylim(0, max(eers) * 1.3)
ax.axhline(y=eers[0], color='#1B5E20', linestyle='--', lw=0.8, alpha=0.7)

plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig4_ablation.pdf')
plt.savefig(f'{OUT_DIR}/fig4_ablation.png')
plt.close()
print("Figure 4 saved")
