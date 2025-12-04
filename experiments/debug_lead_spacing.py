#!/usr/bin/env python3
"""
Debug lead spacing and boundaries
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads

img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

row_0 = rows[0]
row_image = img[row_0['y_start']:row_0['y_end'], row_0['x_start']:row_0['x_end']]

print(f"Row 0 dimensions: {row_image.shape}")
print(f"Width: {row_image.shape[1]} pixels")

# Get leads with current splitting
leads = split_row_into_leads(row_0, img)

# Visualize
fig, axes = plt.subplots(2, 1, figsize=(20, 8))

# Row image with current lead boundaries
axes[0].imshow(cv2.cvtColor(row_image, cv2.COLOR_BGR2RGB))
axes[0].set_title('Row 0 with Current Lead Boundaries', fontweight='bold', fontsize=14)

colors = ['red', 'blue', 'green', 'orange']
for i, lead in enumerate(leads):
    x_start = lead['x_start'] - row_0['x_start']
    x_end = lead['x_end'] - row_0['x_start']
    axes[0].axvline(x_start, color=colors[i], linewidth=2, linestyle='--',
                    label=f'Lead {i}: {x_start}-{x_end} ({x_end-x_start}px)')
    axes[0].axvline(x_end, color=colors[i], linewidth=2, linestyle='--')

axes[0].legend(loc='upper right')
axes[0].set_xlabel('X (pixels)')

# Horizontal projection to find vertical separators
gray = cv2.cvtColor(row_image, cv2.COLOR_BGR2GRAY)
vertical_projection = np.sum(gray < 120, axis=0)  # Dark pixels per column

axes[1].plot(vertical_projection, 'k-', linewidth=1)
axes[1].set_title('Vertical Projection (dark pixels per column) - Dips indicate vertical separators', fontweight='bold')
axes[1].set_xlabel('X (pixels)')
axes[1].set_ylabel('Dark pixel count')
axes[1].grid(True, alpha=0.3)

# Mark current boundaries
for i, lead in enumerate(leads):
    x_start = lead['x_start'] - row_0['x_start']
    x_end = lead['x_end'] - row_0['x_start']
    axes[1].axvline(x_start, color=colors[i], linewidth=2, linestyle='--', alpha=0.5)
    axes[1].axvline(x_end, color=colors[i], linewidth=2, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('outputs/lead_spacing_debug.png', dpi=150)
print("\nSaved: outputs/lead_spacing_debug.png")

# Look for vertical separators (columns with many dark pixels)
separator_threshold = np.percentile(vertical_projection, 90)
separator_candidates = np.where(vertical_projection > separator_threshold)[0]

if len(separator_candidates) > 0:
    # Group consecutive pixels
    separators = []
    current_group = [separator_candidates[0]]

    for i in range(1, len(separator_candidates)):
        if separator_candidates[i] - separator_candidates[i-1] <= 5:
            current_group.append(separator_candidates[i])
        else:
            separators.append(int(np.mean(current_group)))
            current_group = [separator_candidates[i]]

    if current_group:
        separators.append(int(np.mean(current_group)))

    print(f"\nDetected vertical separators at: {separators}")
    print(f"Gaps between separators:")
    for i in range(len(separators) - 1):
        gap = separators[i+1] - separators[i]
        print(f"  Separator {i} to {i+1}: {gap} pixels")
