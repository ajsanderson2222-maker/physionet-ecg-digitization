#!/usr/bin/env python3
"""
Detect if rapid spikes manifest as vertically-separated pixels in single columns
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
from signal_extractor import find_baseline
from calibration_pulse_detector import extract_baseline_from_pulse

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

height, width = lead_image.shape[:2]

# Analyze each column
vertical_spreads = []
pixel_counts = []
has_gaps = []

for col in range(width):
    column_bgr = lead_image[:, col, :]
    b = column_bgr[:, 0]
    g = column_bgr[:, 1]
    r = column_bgr[:, 2]

    # Find black pixels
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        black_positions = np.where(black_mask)[0]

        # Skip text labels
        if len(black_positions) > 20:
            continue

        # Calculate vertical spread
        y_min = np.min(black_positions)
        y_max = np.max(black_positions)
        spread = y_max - y_min

        vertical_spreads.append(spread)
        pixel_counts.append(len(black_positions))

        # Check for gaps (non-contiguous pixels = rapid change)
        if len(black_positions) > 1:
            gaps = np.diff(black_positions)
            max_gap = np.max(gaps)
            has_gaps.append(max_gap > 2)  # Gap of 3+ pixels
        else:
            has_gaps.append(False)

vertical_spreads = np.array(vertical_spreads)
pixel_counts = np.array(pixel_counts)
has_gaps = np.array(has_gaps)

print("=" * 70)
print("VERTICAL PIXEL DISTRIBUTION ANALYSIS")
print("=" * 70)
print(f"Total columns analyzed: {len(vertical_spreads)}")
print()

print("Vertical spread (y_max - y_min in each column):")
print(f"  Mean:   {np.mean(vertical_spreads):.2f} pixels")
print(f"  Median: {np.median(vertical_spreads):.2f} pixels")
print(f"  Max:    {np.max(vertical_spreads):.2f} pixels")
print(f"  Std:    {np.std(vertical_spreads):.2f} pixels")
print()

print("Pixel count per column:")
print(f"  Mean:   {np.mean(pixel_counts):.2f}")
print(f"  Median: {np.median(pixel_counts):.2f}")
print(f"  Max:    {np.max(pixel_counts):.2f}")
print()

print(f"Columns with gaps (rapid changes): {np.sum(has_gaps)} ({np.sum(has_gaps)/len(has_gaps)*100:.1f}%)")
print(f"Columns with spread > 5 pixels: {np.sum(vertical_spreads > 5)} ({np.sum(vertical_spreads > 5)/len(vertical_spreads)*100:.1f}%)")
print(f"Columns with spread > 10 pixels: {np.sum(vertical_spreads > 10)} ({np.sum(vertical_spreads > 10)/len(vertical_spreads)*100:.1f}%)")
print()

# Find columns with largest spreads
large_spread_indices = np.where(vertical_spreads > 10)[0]
print(f"Found {len(large_spread_indices)} columns with spread > 10 pixels")

if len(large_spread_indices) > 0:
    # Visualize a few examples
    num_examples = min(5, len(large_spread_indices))
    fig, axes = plt.subplots(1, num_examples, figsize=(16, 4))

    if num_examples == 1:
        axes = [axes]

    for i in range(num_examples):
        col_idx = large_spread_indices[i]
        ax = axes[i]

        # Extract a window around this column
        window_start = max(0, col_idx - 5)
        window_end = min(width, col_idx + 6)

        window_img = lead_image[:, window_start:window_end]

        ax.imshow(cv2.cvtColor(window_img, cv2.COLOR_BGR2RGB))
        ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', alpha=0.7)
        ax.axvline(col_idx - window_start, color='yellow', linewidth=2, linestyle='--', label=f'Col {col_idx}')
        ax.set_title(f'Spread={vertical_spreads[i]:.0f}px')
        ax.legend(fontsize=8)
        ax.set_xlabel('Pixel')

    plt.suptitle('Columns with Large Vertical Spread (>10 pixels)', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig('outputs/vertical_spread_examples.png', dpi=150, bbox_inches='tight')
    print("Saved: outputs/vertical_spread_examples.png")
else:
    print("No columns with large spread found - trace is consistently thin")

print()
print("CONCLUSION:")
if np.mean(vertical_spreads) < 3:
    print("  - Trace is very thin (mean spread < 3 pixels)")
    print("  - Rapid spikes are NOT visible as vertical spreads in single columns")
    print("  - Issue is likely: spikes occur BETWEEN pixel columns (sub-pixel timing)")
    print("  - Solution: We're limited by spatial resolution ~197Hz sampling")
else:
    print("  - Trace has significant vertical extent")
    print("  - May need to extract multiple values per column for rapid changes")
