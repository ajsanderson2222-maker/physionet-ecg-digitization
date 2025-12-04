#!/usr/bin/env python3
"""
Debug clustering to understand why we're only getting 1 vertical line
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load and process
img_path = "data/train/1006427285/1006427285-0001.png"
image = cv2.imread(img_path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Grid mask (same as preprocessing)
mean_val = np.mean(gray)
threshold_val = min(200, mean_val + 30)
_, grid_mask_threshold = cv2.threshold(gray, int(threshold_val), 255, cv2.THRESH_BINARY)

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lower_pink1 = np.array([0, 20, 180])
upper_pink1 = np.array([10, 100, 255])
lower_pink2 = np.array([160, 20, 180])
upper_pink2 = np.array([180, 100, 255])

pink_mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
pink_mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
pink_mask = cv2.bitwise_or(pink_mask1, pink_mask2)
grid_mask = cv2.bitwise_or(grid_mask_threshold, pink_mask)

# Vertical line detection (CLOSE+OPEN)
close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
closed_mask = cv2.morphologyEx(grid_mask, cv2.MORPH_CLOSE, close_kernel)
vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
vertical_lines_img = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, vertical_kernel)

# Projection
v_projection = np.sum(vertical_lines_img, axis=0)

print(f"Vertical projection stats:")
print(f"  Max: {np.max(v_projection)}")
print(f"  Non-zero count: {np.count_nonzero(v_projection)}")
print(f"  Shape: {v_projection.shape}")

# Threshold
v_max = np.max(v_projection)
if v_max > 0:
    v_threshold = v_max * 0.2
else:
    v_threshold = 0

print(f"  Threshold (20% of max): {v_threshold}")

# Get vertical lines before clustering
vertical_lines_raw = np.where(v_projection > v_threshold)[0]
print(f"  Vertical line positions (before clustering): {len(vertical_lines_raw)}")

# Show some sample positions
if len(vertical_lines_raw) > 0:
    print(f"  First 20 positions: {vertical_lines_raw[:20]}")
    print(f"  Last 20 positions: {vertical_lines_raw[-20:]}")

    # Check spacing
    if len(vertical_lines_raw) > 1:
        diffs = np.diff(vertical_lines_raw)
        print(f"\n  Spacing between consecutive lines:")
        print(f"    Min: {np.min(diffs)}")
        print(f"    Max: {np.max(diffs)}")
        print(f"    Median: {np.median(diffs)}")
        print(f"    Mean: {np.mean(diffs):.1f}")

# Test clustering with different min_distance values
print(f"\nClustering with different min_distance values:")
for min_distance in [1, 3, 5, 10, 15, 20]:
    # Simple clustering
    if len(vertical_lines_raw) == 0:
        clusters = []
    else:
        clusters = []
        current_cluster = [vertical_lines_raw[0]]

        for line in vertical_lines_raw[1:]:
            if line - current_cluster[-1] <= min_distance:
                current_cluster.append(line)
            else:
                clusters.append(int(np.mean(current_cluster)))
                current_cluster = [line]

        clusters.append(int(np.mean(current_cluster)))

    print(f"  min_distance={min_distance:2d}: {len(clusters):4d} clusters")

# Visualize projection
fig, axes = plt.subplots(3, 1, figsize=(20, 10))

axes[0].imshow(vertical_lines_img, cmap='gray')
axes[0].set_title("Vertical Lines Image (CLOSE+OPEN)")
axes[0].axis('off')

axes[1].plot(v_projection)
axes[1].axhline(y=v_threshold, color='r', linestyle='--', label=f'Threshold ({v_threshold:.0f})')
axes[1].set_title(f"Vertical Projection ({len(vertical_lines_raw)} positions above threshold)")
axes[1].set_xlabel("X coordinate")
axes[1].set_ylabel("Projection value")
axes[1].legend()
axes[1].grid(True)

# Zoom into first 500 pixels
axes[2].plot(v_projection[:500])
axes[2].axhline(y=v_threshold, color='r', linestyle='--', label=f'Threshold ({v_threshold:.0f})')
axes[2].set_title("Vertical Projection (first 500 pixels - zoomed)")
axes[2].set_xlabel("X coordinate")
axes[2].set_ylabel("Projection value")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig("outputs/clustering_debug.png", dpi=150, bbox_inches='tight')
print(f"\n✓ Visualization saved to: outputs/clustering_debug.png")
