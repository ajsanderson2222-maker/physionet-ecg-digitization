#!/usr/bin/env python3
"""
Find thick vertical dividing lines between leads
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform

img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Analyze row 0
row_0 = rows[0]
row_image = img[row_0['y_start']:row_0['y_end'], row_0['x_start']:row_0['x_end']]

print(f"Row 0 dimensions: {row_image.shape}")

# Convert to grayscale
gray = cv2.cvtColor(row_image, cv2.COLOR_BGR2GRAY)

# Method 1: Vertical projection - count dark pixels in each column
# Thick vertical lines will have many dark pixels throughout the height
vertical_proj = np.sum(gray < 150, axis=0)  # Count dark pixels per column

# Normalize by height
height = gray.shape[0]
vertical_proj_norm = vertical_proj / height

print(f"\nVertical projection stats:")
print(f"  Mean: {np.mean(vertical_proj_norm):.3f}")
print(f"  Median: {np.median(vertical_proj_norm):.3f}")
print(f"  Max: {np.max(vertical_proj_norm):.3f}")

# Thick dividers will have high proportion of dark pixels (> 0.7 or so)
thick_line_threshold = 0.7  # 70% of column is dark
thick_line_mask = vertical_proj_norm > thick_line_threshold

# Find groups of consecutive thick columns
from scipy import ndimage
labeled, num_features = ndimage.label(thick_line_mask)

dividers = []
for i in range(1, num_features + 1):
    region = np.where(labeled == i)[0]
    if len(region) >= 2:  # At least 2 pixels wide
        center = int(np.mean(region))
        start = region[0]
        end = region[-1]
        width = end - start + 1
        dividers.append({'center': center, 'start': start, 'end': end, 'width': width})

dividers = sorted(dividers, key=lambda x: x['center'])

print(f"\nFound {len(dividers)} thick vertical dividers:")
for i, div in enumerate(dividers):
    print(f"  Divider {i}: x={div['center']:4d} (width={div['width']:2d} px, range={div['start']:4d}-{div['end']:4d})")

# Visualize
fig, axes = plt.subplots(3, 1, figsize=(20, 12))

# Original row with dividers marked
axes[0].imshow(cv2.cvtColor(row_image, cv2.COLOR_BGR2RGB))
axes[0].set_title('Row 0 with Detected Thick Vertical Dividers', fontweight='bold', fontsize=14)

colors = ['red', 'blue', 'green', 'orange', 'purple']
for i, div in enumerate(dividers):
    color = colors[i % len(colors)]
    axes[0].axvline(div['center'], color=color, linewidth=3, linestyle='-',
                    label=f'Divider {i} @ x={div['center']}')
    axes[0].axvspan(div['start'], div['end'], alpha=0.2, color=color)

axes[0].legend(loc='upper right', fontsize=10)
axes[0].set_xlabel('X (pixels)')

# Vertical projection
axes[1].plot(vertical_proj_norm, 'k-', linewidth=1)
axes[1].axhline(thick_line_threshold, color='red', linestyle='--', linewidth=2,
                label=f'Threshold={thick_line_threshold}')
axes[1].set_title('Vertical Projection (proportion of column that is dark)', fontweight='bold')
axes[1].set_xlabel('X (pixels)')
axes[1].set_ylabel('Dark pixel proportion')
axes[1].grid(True, alpha=0.3)
axes[1].legend()

# Mark dividers
for div in dividers:
    axes[1].axvspan(div['start'], div['end'], alpha=0.3, color='yellow')

# Calculate lead regions based on dividers
if len(dividers) >= 3:  # Should have 3 dividers for 4 leads
    lead_regions = []

    # Lead 0: from start to first divider
    lead_regions.append({'start': 0, 'end': dividers[0]['start'], 'label': 'Lead 0 (I)'})

    # Intermediate leads: between dividers
    for i in range(len(dividers) - 1):
        start = dividers[i]['end']
        end = dividers[i+1]['start']
        lead_regions.append({'start': start, 'end': end, 'label': f'Lead {i+1}'})

    # Last lead: from last divider to end
    lead_regions.append({'start': dividers[-1]['end'], 'end': row_image.shape[1],
                        'label': f'Lead {len(dividers)}'})

    # Show lead regions
    print(f"\nLead regions based on dividers:")
    for i, region in enumerate(lead_regions):
        width = region['end'] - region['start']
        duration_mm = width / grid_result['pixels_per_mm']
        duration_s = duration_mm / 25  # 25 mm/s
        print(f"  {region['label']}: x={region['start']:4d} to {region['end']:4d} "
              f"({width:4d} px = {duration_mm:.1f} mm = {duration_s:.3f} s)")

    # Visualize lead regions
    axes[2].imshow(cv2.cvtColor(row_image, cv2.COLOR_BGR2RGB))
    axes[2].set_title('Lead Regions Based on Dividers', fontweight='bold', fontsize=14)

    colors = ['red', 'blue', 'green', 'orange']
    for i, region in enumerate(lead_regions):
        color = colors[i % len(colors)]
        axes[2].axvline(region['start'], color=color, linewidth=2, linestyle='--')
        axes[2].axvline(region['end'], color=color, linewidth=2, linestyle='--')
        # Add text label in middle
        mid = (region['start'] + region['end']) // 2
        axes[2].text(mid, 50, region['label'], fontsize=12, ha='center',
                    bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))

    axes[2].set_xlabel('X (pixels)')

plt.tight_layout()
plt.savefig('outputs/lead_dividers_detection.png', dpi=150)
print("\nSaved: outputs/lead_dividers_detection.png")
