import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Create figure
fig, ax = plt.subplots(figsize=(4.5, 9))
ax.axis('off')

# Define boxes
boxes = [
    "Raw Waveform\n(16 kHz)",
    "WavLM Encoder\n[FROZEN]\n89.6M params",
    "12 Hidden States\n$h_1 \\dots h_{12}$",
    "Learned Weighted Sum\n$w \\in \\mathbb{R}^{12}$, softmax",
    "Attention Pooling\n$z \\in \\mathbb{R}^{768}$",
    "3-Layer MLP\n768$\\rightarrow$256$\\rightarrow$64$\\rightarrow$1\nGELU, Dropout 0.1",
    "Binary Score\n(Bona fide / Spoof)"
]

y_pos = [6.5, 5.3, 4.2, 3.1, 2.0, 0.9, -0.1]
box_height = 0.7
box_width = 3.0
x_pos = 0.5

# Ensure nice math fonts
plt.rcParams['mathtext.fontset'] = 'cm'

for i, (text, y) in enumerate(zip(boxes, y_pos)):
    # styling
    if 'FROZEN' in text:
        facecolor = '#e0e0e0'
        edgecolor = '#757575'
        linestyle = '--'
        lw = 1.5
    elif 'Score' in text:
        facecolor = '#f1f8e9'
        edgecolor = '#689f38'
        linestyle = '-'
        lw = 2.0
    else:
        facecolor = '#e3f2fd'
        edgecolor = '#1976d2'
        linestyle = '-'
        lw = 1.5

    # Draw box
    rect = patches.FancyBboxPatch(
        (x_pos - box_width/2, y - box_height/2),
        box_width, box_height,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        edgecolor=edgecolor,
        facecolor=facecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3
    )
    ax.add_patch(rect)
    
    # Add text
    fontweight = 'normal'
    if 'Score' in text or 'Raw' in text: fontweight = 'bold'
    
    ax.text(x_pos, y, text, ha='center', va='center', fontsize=12, 
            fontfamily='sans-serif', color='black', fontweight=fontweight, zorder=4)

    # Draw arrows
    if i < len(boxes) - 1:
        start_y = y - box_height/2 - 0.1
        end_y = y_pos[i+1] + box_height/2 + 0.1
        
        ax.annotate(
            "",
            xy=(x_pos, end_y),
            xytext=(x_pos, start_y),
            arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", color='#424242', lw=2),
            zorder=2
        )

plt.xlim(-1.5, 2.5)
plt.ylim(-0.8, 7.2)
plt.tight_layout()

# Save locally to scripts dir
plt.savefig('../Results/phase15outputs/architecture_diagram.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('../submission_package/architecture_diagram.pdf', format='pdf', bbox_inches='tight', dpi=300)
print("Architecture diagrams generated successfully!")
