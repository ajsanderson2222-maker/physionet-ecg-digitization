#!/usr/bin/env python3
"""
Manually verify grid spacing by measuring pixel distances
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent

img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)

# Get grid detection result
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

print("Grid detection result:")
print(f"  Horizontal spacing: {grid_result['h_spacing']:.2f} px")
print(f"  Vertical spacing: {grid_result['v_spacing']:.2f} px")
print(f"  Pixels per mm: {grid_result['pixels_per_mm']:.2f} px/mm")
print()

# Let's manually verify by looking at a clean region
# Use ORIGINAL image (not preprocessed) to see grid lines
# Take a horizontal slice and measure distances between grid lines
test_row = 1000  # Middle of image
horizontal_slice = img[test_row, :]

# Convert to grayscale for analysis
if len(horizontal_slice.shape) == 3:
    gray_slice = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[test_row, :]
else:
    gray_slice = horizontal_slice

# Grid lines are dark
dark_threshold = 120
dark_pixels = gray_slice < dark_threshold

# Find groups of consecutive dark pixels (grid lines)
# Each grid line is typically 1-2 pixels thick
changes = np.diff(dark_pixels.astype(int))
line_starts = np.where(changes == 1)[0] + 1
line_ends = np.where(changes == -1)[0] + 1

# Line centers
line_centers = []
for start, end in zip(line_starts, line_ends):
    if end - start < 5:  # Grid lines are thin
        center = (start + end) // 2
        line_centers.append(center)

line_centers = np.array(line_centers)

# Calculate spacing between consecutive lines
spacings = np.array([])
if len(line_centers) > 10:
    spacings = np.diff(line_centers)

    # Filter out very small spacings (noise)
    spacings = spacings[spacings > 3]

    print(f"Found {len(line_centers)} vertical grid lines")
    print(f"Spacings between consecutive lines:")
    print(f"  Mean: {np.mean(spacings):.2f} pixels")
    print(f"  Median: {np.median(spacings):.2f} pixels")
    print(f"  Std: {np.std(spacings):.2f} pixels")
    print(f"  Min: {np.min(spacings):.0f} pixels")
    print(f"  Max: {np.max(spacings):.0f} pixels")
    print()

    # Histogram of spacings
    unique, counts = np.unique(spacings.round().astype(int), return_counts=True)
    print("Spacing histogram (rounded to nearest pixel):")
    for spacing, count in zip(unique, counts):
        if count > 5:
            print(f"  {spacing} px: {count} occurrences {'*' * min(count, 50)}")

# Visualize
fig, axes = plt.subplots(3, 1, figsize=(16, 10))

# Full horizontal slice
axes[0].plot(gray_slice, 'k-', linewidth=0.5)
axes[0].set_title(f'Horizontal slice at y={test_row}', fontweight='bold')
axes[0].axhline(dark_threshold, color='red', linestyle='--', label='Dark threshold')
axes[0].set_ylabel('Grayscale value')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Mark detected line centers
for center in line_centers[:50]:  # First 50 lines
    axes[0].axvline(center, color='blue', alpha=0.3, linewidth=1)

# Zoomed view of first 400 pixels
axes[1].plot(gray_slice[:400], 'k-', linewidth=1)
axes[1].set_title('Zoomed view (first 400 pixels) - Count grid lines manually', fontweight='bold')
axes[1].axhline(dark_threshold, color='red', linestyle='--', alpha=0.5)
axes[1].set_ylabel('Grayscale value')
axes[1].set_xlabel('X (pixels)')
axes[1].grid(True, alpha=0.3)

# Mark line centers in zoomed view
zoom_lines = line_centers[line_centers < 400]
for i, center in enumerate(zoom_lines):
    axes[1].axvline(center, color='blue', alpha=0.5, linewidth=1)
    if i < 10:  # Label first 10
        axes[1].text(center, 250, str(i), fontsize=8, ha='center', color='blue')

# Spacing histogram
if len(spacings) > 0:
    axes[2].hist(spacings, bins=50, edgecolor='black')
    axes[2].axvline(np.median(spacings), color='red', linewidth=2, linestyle='--',
                    label=f'Median: {np.median(spacings):.2f} px')
    axes[2].set_title('Distribution of grid line spacings', fontweight='bold')
    axes[2].set_xlabel('Spacing (pixels)')
    axes[2].set_ylabel('Count')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/grid_spacing_verification.png', dpi=150)
print("\nSaved: outputs/grid_spacing_verification.png")

# Manual count in first 400 pixels
if len(zoom_lines) > 0:
    print(f"\nIn first 400 pixels:")
    print(f"  Number of grid lines: {len(zoom_lines)}")
    print(f"  Expected at 8 px/mm (1mm spacing): 400 / 8 = 50 lines")
    print(f"  Expected at 40 px (5mm spacing): 400 / 40 = 10 lines")
    print(f"  Actual: {len(zoom_lines)} lines")
