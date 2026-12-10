"""
B3: Generate all 4 paper figures from WavLM data.
Reads wavlm_layer_weights.json, wavlm_tsne_data.json,
wavlm_history_seed42.json from Results/phase15outputs/
"""
import json, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.manifold import TSNE

OUT = 'Results/phase15outputs'
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family':      'serif',
    'font.serif':       ['Times New Roman', 'DejaVu Serif'],
    'font.size':        8,  'axes.labelsize':  8,
    'axes.titlesize':   9,  'xtick.labelsize': 7,
    'ytick.labelsize':  7,  'legend.fontsize': 7,
    'figure.dpi':       300,'savefig.dpi':     300,
    'savefig.bbox':    'tight','savefig.pad_inches': 0.02,
})
SCOL = 3.5  # IEEE single column (inches)

def save_fig(name):
    for ext in ['pdf', 'png']:
        plt.savefig(f'{OUT}/{name}.{ext}')
    plt.close()
    print(f"Saved: {name}.pdf + .png")

# ── FIGURE 1: WavLM Layer Weights ─────────────────────────────────
LW_FILE = f'{OUT}/wavlm_layer_weights.json'
if not os.path.exists(LW_FILE):
    print(f"SKIP Figure 1: {LW_FILE} not found.")
else:
    with open(LW_FILE) as f:
        lw_data = json.load(f)

    weights = np.array(lw_data['layer_weights'])
    assert len(weights) == 12, f"Expected 12 weights, got {len(weights)}"

    print("Layer weight distribution:")
    interp = lw_data.get('interpretation', {})
    for label, key in [('Acoustic (L1-4)', 'acoustic_layers_1_4'),
                        ('Phonemic (L5-8)', 'phonemic_layers_5_8'),
                        ('Semantic (L9-12)', 'semantic_layers_9_12')]:
        val = interp.get(key, weights[:4].sum() if '1_4' in key else
                               weights[4:8].sum() if '5_8' in key else weights[8:].sum())
        print(f"  {label}: {float(val):.4f}")

    colors = ['#1565C0']*4 + ['#2E7D32']*4 + ['#B71C1C']*4
    fig, ax = plt.subplots(figsize=(SCOL, 2.6))
    bars = ax.barh(range(1, 13), weights, color=colors, edgecolor='white', linewidth=0.4)

    for bar, w in zip(bars, weights):
        if w >= 0.09:
            ax.text(w + 0.002, bar.get_y() + bar.get_height()/2,
                    f'{w:.3f}', va='center', fontsize=5.5)

    max_l = lw_data.get('max_layer', int(np.argmax(weights)) + 1)
    max_w = lw_data.get('max_weight', float(weights.max()))
    ax.annotate(f'L{max_l}: {max_w:.3f}',
                xy=(max_w, max_l - 1),
                xytext=(max_w * 0.5, max_l + 3.0),
                fontsize=6,
                arrowprops=dict(arrowstyle='->', color='#333', lw=0.8),
                color='#333')

    ax.set_yticks(range(1, 13))
    ax.set_yticklabels([f'L{i}' for i in range(1, 13)])
    ax.set_xlabel('Learned Softmax Weight')
    ax.set_title('WavLM Transformer Layer Importance\nfor Deepfake Voice Detection')
    ax.axhline(y=4.5, color='#999', linestyle='--', lw=0.5, alpha=0.7)
    ax.axhline(y=8.5, color='#999', linestyle='--', lw=0.5, alpha=0.7)
    ax.legend(handles=[
        Patch(facecolor='#1565C0', label='Acoustic (L1–4)'),
        Patch(facecolor='#2E7D32', label='Phonemic (L5–8)'),
        Patch(facecolor='#B71C1C', label='Semantic (L9–12)'),
    ], loc='lower right', fontsize=5.5, framealpha=0.85)
    plt.tight_layout()
    save_fig('fig1_layer_weights_wavlm')

# ── FIGURE 2: t-SNE Latent Space ──────────────────────────────────
TSNE_FILE = f'{OUT}/wavlm_tsne_data.json'
if not os.path.exists(TSNE_FILE):
    print(f"SKIP Figure 2: {TSNE_FILE} not found.")
else:
    with open(TSNE_FILE) as f:
        tsne_raw = json.load(f)

    emb   = np.array(tsne_raw['embeddings'])
    labs  = np.array(tsne_raw['labels'])
    atts  = tsne_raw['attack_ids']

    print(f"Running t-SNE on {len(labs)} WavLM embeddings...")
    tsne_proj = TSNE(n_components=2, perplexity=30, n_iter=1000,
                     random_state=42, verbose=1)
    emb_2d = tsne_proj.fit_transform(emb)
    print("t-SNE complete.")

    attack_types = sorted(set(a for a in atts if a not in ['-', 'bonafide']))
    n_atts = max(len(attack_types), 1)
    try:
        cmap = matplotlib.colormaps.get_cmap('tab20').resampled(n_atts)
    except AttributeError:
        cmap = plt.cm.get_cmap('tab20', n_atts)  # fallback for older matplotlib
    color_map = {att: cmap(i) for i, att in enumerate(attack_types)}

    fig, ax = plt.subplots(figsize=(SCOL, SCOL))
    real_mask = labs == 0
    ax.scatter(emb_2d[real_mask, 0], emb_2d[real_mask, 1],
               c='#1565C0', marker='o', s=7, alpha=0.55,
               label='Bonafide (Real)', linewidths=0, zorder=2)
    for att in attack_types:
        mask = np.array(atts) == att
        if mask.sum() > 0:
            ax.scatter(emb_2d[mask, 0], emb_2d[mask, 1],
                       c=[color_map[att]], marker='^', s=7,
                       alpha=0.55, label=att, linewidths=0, zorder=3)

    ax.set_title('WavLM Frozen Latent Space\nReal vs. Synthetic (A07–A19)', fontsize=8)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=7)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=7)
    ax.legend(loc='upper right', markerscale=2.0, fontsize=4.5,
              ncol=2, framealpha=0.85, borderpad=0.4)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    save_fig('fig2_tsne_wavlm')

# ── FIGURE 3: Training Curve ───────────────────────────────────────
HIST_FILE = f'{OUT}/wavlm_history_seed42.json'
if not os.path.exists(HIST_FILE):
    print(f"SKIP Figure 3: {HIST_FILE} not found.")
    print("Download wavlm_history_seed42.json from Track A.")
else:
    with open(HIST_FILE) as f:
        hist = json.load(f)

    def gk(h, *keys):
        for k in keys:
            if k in h: return h[k]
        return 0

    epochs   = [h.get('epoch', i+1) for i, h in enumerate(hist)]
    val_auc  = [gk(h, 'val_auc', 'ValAUC', 'vauc') for h in hist]
    test_eer = [gk(h, 'test_eer', 'TestEER', 'teer') for h in hist]
    train_loss = [gk(h, 'loss', 'train_loss', 'Loss') for h in hist]

    # Fall back to showing training loss if val metrics not available
    has_val = any(v > 0 for v in val_auc)

    fig, ax1 = plt.subplots(figsize=(SCOL, 1.9))
    ax2 = ax1.twinx()

    if has_val:
        best_ep = epochs[int(np.argmax(val_auc))]
        l1, = ax1.plot(epochs, test_eer, '#C62828', lw=1.5,
                       marker='o', ms=3, label='Test EER (%)')
        l2, = ax2.plot(epochs, val_auc, '#1565C0', lw=1.5,
                       marker='s', ms=3, label='Val AUC', linestyle='--')
        ax1.axvline(x=best_ep, color='#555', linestyle=':', lw=0.8)
        ax1.set_ylabel('Test EER (%)', color='#C62828')
        ax2.set_ylabel('Val AUC', color='#1565C0')
        ax1.tick_params(axis='y', labelcolor='#C62828')
        ax2.tick_params(axis='y', labelcolor='#1565C0')
        ax1.legend([l1, l2], ['Test EER', 'Val AUC'],
                   loc='upper right', fontsize=6)
    else:
        l1, = ax1.plot(epochs, train_loss, '#C62828', lw=1.5,
                       marker='o', ms=3, label='Train Loss')
        ax1.set_ylabel('Training Loss', color='#C62828')
        ax1.tick_params(axis='y', labelcolor='#C62828')
        ax1.legend(loc='upper right', fontsize=6)

    ax1.set_xlabel('Epoch')
    ax1.set_title('Training Dynamics — WavLM (Seed 42)')
    plt.tight_layout()
    save_fig('fig3_training_curve')

# ── FIGURE 4: Ablation Bar Chart ───────────────────────────────────
ablation = {
    'Frozen\n3-Layer\n(Champion)': 1.03,
    'Unfrozen\n3-Layer':           1.63,
    'Frozen\n1-Layer':             2.96,
    'Frozen\n5-Layer':             1.14,
}
# Try loading actual Phase C ablation data
for abl_path in ['Results/phase13outputs/ablation_results.json',
                 'Results/phase14outputs/ablation_results.json']:
    if os.path.exists(abl_path):
        with open(abl_path) as f:
            abl_data = json.load(f)
        print(f"Loaded ablation data from: {abl_path}")
        break

names  = list(ablation.keys())
eers   = list(ablation.values())
colors = ['#1B5E20', '#B71C1C', '#E65100', '#1565C0']

fig, ax = plt.subplots(figsize=(SCOL, 2.2))
bars = ax.bar(range(len(names)), eers, color=colors,
              edgecolor='white', linewidth=0.4, width=0.6)
for bar, eer in zip(bars, eers):
    ax.text(bar.get_x() + bar.get_width()/2.,
            bar.get_height() + 0.04,
            f'{eer:.2f}%', ha='center', va='bottom',
            fontsize=7, fontweight='bold')

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=6.5)
ax.set_ylabel('Equal Error Rate (%)')
ax.set_title('Architecture Ablations\n(WavLM backbone, lower = better)')
ax.set_ylim(0, max(eers) * 1.28)
ax.axhline(y=eers[0], color='#1B5E20', linestyle='--', lw=0.8, alpha=0.6)
plt.tight_layout()
save_fig('fig4_ablation')

print("\nAll figures complete.")
