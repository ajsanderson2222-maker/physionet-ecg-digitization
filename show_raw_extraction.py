#!/usr/bin/env python3
"""
Show RAW extraction data - every pixel detected, no aggregation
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
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline

# Load data
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

px_per_mm = 7.895
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]
lead_image = lead_i['image']

baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

print("=" * 70)
print("RAW PIXEL EXTRACTION - NO AGGREGATION")
print("=" * 70)
print()

height, width = lead_image.shape[:2]
print(f"Lead image: {width} × {height}")
print(f"Baseline: y={baseline_y:.1f}")
print()

# Extract RAW - all detected pixels
raw_x_positions = []  # Column index
raw_y_positions = []  # Y coordinate of detected pixel
raw_amplitudes = []   # Amplitude relative to baseline

median_amplitudes = []  # For comparison

for col in range(width):
    column_bgr = lead_image[:, col, :]
    b = column_bgr[:, 0]
    g = column_bgr[:, 1]
    r = column_bgr[:, 2]

    # Same detection as current method
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        black_positions = np.where(black_mask)[0]

        # Skip text labels
        if len(black_positions) > 20:
            continue

        # Store ALL detected pixels (raw)
        for y_pos in black_positions:
            raw_x_positions.append(col)
            raw_y_positions.append(y_pos)
            amplitude = baseline_y - y_pos
            raw_amplitudes.append(amplitude)

        # Also compute median (current method) for comparison
        median_y = np.median(black_positions)
        median_amplitudes.append(baseline_y - median_y)
    else:
        median_amplitudes.append(np.nan)

raw_x_positions = np.array(raw_x_positions)
raw_y_positions = np.array(raw_y_positions)
raw_amplitudes = np.array(raw_amplitudes)
median_amplitudes = np.array(median_amplitudes)

print(f"RAW DETECTION:")
print(f"  Total pixels detected: {len(raw_x_positions)}")
print(f"  Pixels per column (avg): {len(raw_x_positions) / width:.2f}")
print(f"  Amplitude range: [{raw_amplitudes.min():.1f}, {raw_amplitudes.max():.1f}] pixels")
print()

print(f"MEDIAN AGGREGATION:")
print(f"  Samples: {np.sum(~np.isnan(median_amplitudes))}")
print(f"  Amplitude range: [{np.nanmin(median_amplitudes):.1f}, {np.nanmax(median_amplitudes):.1f}] pixels")
print()

# Statistics on multi-pixel columns
columns_with_pixels = {}
for x, y in zip(raw_x_positions, raw_y_positions):
    if x not in columns_with_pixels:
        columns_with_pixels[x] = []
    columns_with_pixels[x].append(y)

spreads = []
for col, y_vals in columns_with_pixels.items():
    if len(y_vals) > 1:
        spread = max(y_vals) - min(y_vals)
        spreads.append(spread)

print(f"MULTI-PIXEL COLUMNS:")
print(f"  Columns with >1 pixel: {len(spreads)} / {len(columns_with_pixels)} ({100*len(spreads)/len(columns_with_pixels):.1f}%)")
if len(spreads) > 0:
    print(f"  Vertical spread: mean={np.mean(spreads):.1f}, max={np.max(spreads):.0f} pixels")
print()

# Visualize
fig, axes = plt.subplots(4, 1, figsize=(18, 14))

# 1. Lead image with all detected pixels marked
ax = axes[0]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.scatter(raw_x_positions, raw_y_positions, c='yellow', s=1, alpha=0.5, label=f'{len(raw_x_positions)} detected pixels')
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax.set_title('Lead I Image with ALL Detected Pixels (Yellow)', fontweight='bold', fontsize=14)
ax.legend()
ax.set_xlabel('X (pixels)')
ax.set_ylabel('Y (pixels)')

# 2. Raw pixel scatter (amplitude vs x position)
ax = axes[1]
ax.scatter(raw_x_positions, raw_amplitudes, c='blue', s=2, alpha=0.3, label='Every detected pixel')
ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
ax.set_title('RAW Pixel Amplitudes (No Aggregation)', fontweight='bold', fontsize=12)
ax.set_xlabel('Column (pixels)')
ax.set_ylabel('Amplitude (pixels from baseline)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, width)

# 3. Median aggregated signal
ax = axes[2]
x_median = np.arange(len(median_amplitudes))
valid = ~np.isnan(median_amplitudes)
ax.plot(x_median[valid], median_amplitudes[valid], 'g-', linewidth=1, label='Median per column')
ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
ax.set_title('MEDIAN Aggregated Signal (Current Method)', fontweight='bold', fontsize=12)
ax.set_xlabel('Column (pixels)')
ax.set_ylabel('Amplitude (pixels from baseline)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, width)

# 4. Closeup comparison - raw vs median
ax = axes[3]
# Pick an interesting region
start_col = 100
end_col = 200

# Get raw data in this region
region_mask = (raw_x_positions >= start_col) & (raw_x_positions < end_col)
region_x = raw_x_positions[region_mask]
region_amp = raw_amplitudes[region_mask]

# Get median data in this region
median_region = median_amplitudes[start_col:end_col]
x_region = np.arange(start_col, end_col)

ax.scatter(region_x, region_amp, c='blue', s=10, alpha=0.5, label='Raw pixels', zorder=1)
valid_region = ~np.isnan(median_region)
ax.plot(x_region[valid_region], median_region[valid_region], 'g-', linewidth=2,
        label='Median aggregated', zorder=2)
ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
ax.set_title(f'Closeup: Columns {start_col}-{end_col}', fontweight='bold', fontsize=12)
ax.set_xlabel('Column (pixels)')
ax.set_ylabel('Amplitude (pixels from baseline)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(start_col, end_col)

plt.tight_layout()
plt.savefig('outputs/raw_extraction_no_aggregation.png', dpi=150, bbox_inches='tight')
print("=" * 70)
print("Saved: outputs/raw_extraction_no_aggregation.png")
print()
print("This shows:")
print("  1. Every detected pixel (yellow dots on image)")
print("  2. Raw amplitudes (no median/averaging)")
print("  3. Current median aggregation for comparison")
print("  4. Closeup showing how median smooths the raw data")
