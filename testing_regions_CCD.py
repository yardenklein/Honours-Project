import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# SLM resolution
SLM_RES_X = 1920
SLM_RES_Y = 1200

# Background
dummy = np.zeros((SLM_RES_Y, SLM_RES_X))

# Parameters (slightly downsized)
box_size = 260     # was 300
gap = 260          # was 300

# Center
cx = SLM_RES_X // 2
cy = SLM_RES_Y // 2

# Box coordinates
regions = {
    "Up":    (cy - gap - box_size, cx - box_size // 2),
    "Down":  (cy + gap,             cx - box_size // 2),
    "Left":  (cy - box_size // 2,   cx - gap - box_size),
    "Right": (cy - box_size // 2,   cx + gap)
}

# Plotting
fig, ax = plt.subplots(figsize=(12, 7))
ax.imshow(dummy, cmap='gray')
ax.set_title("Cleanly Framed Symmetric Action Regions (No Touching Edges)")

for name, (y, x) in regions.items():
    rect = patches.Rectangle((x, y), box_size, box_size,
                             linewidth=2, edgecolor='red', facecolor='none')
    ax.add_patch(rect)
    ax.text(x + 5, y + 20, name, color='red', fontsize=12, fontweight='bold')

ax.set_xlim([0, SLM_RES_X])
ax.set_ylim([SLM_RES_Y, 0])  # Top-left origin convention
plt.tight_layout()
plt.show()
