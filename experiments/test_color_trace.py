#!/usr/bin/env python3
"""
Test color-based trace extraction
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

img_original = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

rows = detect_ecg_rows_by_waveform(img_original, grid_result, debug=False)
leads = split_row_into_leads(rows[1], img_original)
lead_ii = leads[0]['image']

# Crop to a region with clear waveform (skip calibration pulse)
test_region = lead_ii[:, 200:350]

print("="*80)
print("COLOR-BASED TRACE EXTRACTION TEST")
print("="*80)

# Convert to different color spaces
bgr = test_region
gray = cv2.cvtColor(test_region, cv2.COLOR_BGR2GRAY)
hsv = cv2.cvtColor(test_region, cv2.COLOR_BGR2HSV)

# Method 1: Grayscale threshold (current method)
gray_dark = gray < 120

# Method 2: Black pixels in BGR (all channels low)
# Black: R, G, B all low
# Red grid: R high, G low, B low
b, g, r = cv2.split(bgr)

# True black pixels: ALL channels are dark
black_mask = (r < 80) & (g < 80) & (b < 80)

# Method 3: Even stricter - very dark and low saturation in HSV
# Black has low V (value) and can have any H, S
h, s, v = cv2.split(hsv)
black_hsv = v < 100  # Very dark

# Visualize
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

# Row 1: Original and channels
axes[0, 0].imshow(cv2.cvtColor(test_region, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title('Original Color Image', fontweight='bold')
axes[0, 0].axis('off')

axes[0, 1].imshow(gray, cmap='gray')
axes[0, 1].set_title('Grayscale', fontweight='bold')
axes[0, 1].axis('off')

axes[0, 2].imshow(r, cmap='Reds')
axes[0, 2].set_title('Red Channel', fontweight='bold')
axes[0, 2].axis('off')

# Row 2: Masks
axes[1, 0].imshow(gray_dark, cmap='gray')
axes[1, 0].set_title(f'Method 1: Gray < 120\n({np.sum(gray_dark)} pixels)', fontweight='bold')
axes[1, 0].axis('off')

axes[1, 1].imshow(black_mask, cmap='gray')
axes[1, 1].set_title(f'Method 2: RGB all < 80\n({np.sum(black_mask)} pixels)', fontweight='bold')
axes[1, 1].axis('off')

axes[1, 2].imshow(black_hsv, cmap='gray')
axes[1, 2].set_title(f'Method 3: HSV V < 100\n({np.sum(black_hsv)} pixels)', fontweight='bold')
axes[1, 2].axis('off')

# Row 3: Overlays
overlay1 = test_region.copy()
overlay1[gray_dark] = [0, 255, 0]  # Green

overlay2 = test_region.copy()
overlay2[black_mask] = [0, 255, 0]  # Green

overlay3 = test_region.copy()
overlay3[black_hsv] = [0, 255, 0]  # Green

axes[2, 0].imshow(cv2.cvtColor(overlay1, cv2.COLOR_BGR2RGB))
axes[2, 0].set_title('Method 1 Overlay', fontweight='bold')
axes[2, 0].axis('off')

axes[2, 1].imshow(cv2.cvtColor(overlay2, cv2.COLOR_BGR2RGB))
axes[2, 1].set_title('Method 2 Overlay (BEST?)', fontweight='bold')
axes[2, 1].axis('off')

axes[2, 2].imshow(cv2.cvtColor(overlay3, cv2.COLOR_BGR2RGB))
axes[2, 2].set_title('Method 3 Overlay', fontweight='bold')
axes[2, 2].axis('off')

plt.tight_layout()
plt.savefig('outputs/color_trace_comparison.png', dpi=150)
print("\nSaved: outputs/color_trace_comparison.png")

# Analyze column profile
col = 75
print(f"\nColumn {col} analysis:")
print(f"  Gray < 120: {np.sum(gray[:, col] < 120)} pixels")
print(f"  Black (RGB): {np.sum(black_mask[:, col])} pixels")
print(f"  Black (HSV): {np.sum(black_hsv[:, col])} pixels")

# Check if black mask captures ONLY the trace
print(f"\nBlack mask statistics:")
print(f"  Total black pixels: {np.sum(black_mask)}")
print(f"  Image size: {test_region.shape[0]} × {test_region.shape[1]} = {test_region.shape[0] * test_region.shape[1]}")
print(f"  Percentage: {100 * np.sum(black_mask) / (test_region.shape[0] * test_region.shape[1]):.2f}%")

print("\n" + "="*80)
