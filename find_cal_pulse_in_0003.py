#!/usr/bin/env python3
"""
Find the actual location of the calibration pulse in -0003
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform

# Load -0003
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

# Find leftmost vertical grid line
edges = cv2.Canny(img_preprocessed, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)

vertical_lines = []
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 85 <= angle <= 95:
            vertical_lines.append((x1, y1, x2, y2))

leftmost_grid_x = min([min(x1, x2) for x1, y1, x2, y2 in vertical_lines]) if vertical_lines else 0

print("=" * 70)
print("FINDING CALIBRATION PULSE IN -0003")
print("=" * 70)
print(f"Leftmost grid line: x = {leftmost_grid_x}")

# Detect rows
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
row_0 = rows[0]

y_start = row_0['y_start']
y_end = row_0['y_end']
x_start = row_0['x_start']
x_end = row_0['x_end']

print(f"Row 0: y=[{y_start}, {y_end}], x=[{x_start}, {x_end}]")

# Extract row image
row_image = img[y_start:y_end, x_start:x_end]
print(f"Row image: {row_image.shape[1]} x {row_image.shape[0]} pixels")

# Look for calibration pulse by finding columns with very high vertical extent
# Cal pulse is a tall vertical line (typically 1mV = 80-100 pixels tall)

px_per_mm = img.shape[1] / 280.0
print(f"Calibration: {px_per_mm:.3f} px/mm")

# Scan each column for vertical extent
cal_pulse_candidates = []

for col in range(min(300, row_image.shape[1])):  # Only scan first 300 columns
    column_bgr = row_image[:, col, :]
    b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]

    # Use threshold 90 for -0003
    dark_mask = (r < 90) & (g < 90) & (b < 90)

    if np.any(dark_mask):
        dark_positions = np.where(dark_mask)[0]
        vertical_extent = np.max(dark_positions) - np.min(dark_positions)
        num_pixels = len(dark_positions)

        # Cal pulse is typically >50 pixels tall
        if vertical_extent > 50:
            cal_pulse_candidates.append({
                'col': col,
                'col_abs': x_start + col,
                'extent': vertical_extent,
                'num_pixels': num_pixels,
                'y_min': np.min(dark_positions),
                'y_max': np.max(dark_positions)
            })

print(f"\nFound {len(cal_pulse_candidates)} calibration pulse candidates:")
print(f"{'Col (rel)':<10} {'Col (abs)':<10} {'Extent':<10} {'Pixels':<10} {'Y range'}")
print("-" * 60)
for c in cal_pulse_candidates[:20]:
    print(f"{c['col']:<10} {c['col_abs']:<10} {c['extent']:<10} {c['num_pixels']:<10} [{c['y_min']}, {c['y_max']}]")

# The calibration pulse is typically a cluster of tall columns
# Find the rightmost column of the cal pulse (where Lead I signal starts)
if len(cal_pulse_candidates) > 0:
    # Group consecutive columns
    groups = []
    current_group = [cal_pulse_candidates[0]]

    for c in cal_pulse_candidates[1:]:
        if c['col'] - current_group[-1]['col'] <= 5:  # Within 5 pixels
            current_group.append(c)
        else:
            groups.append(current_group)
            current_group = [c]
    groups.append(current_group)

    print(f"\nFound {len(groups)} groups of tall columns:")
    for i, group in enumerate(groups):
        start_col = group[0]['col']
        end_col = group[-1]['col']
        avg_extent = np.mean([c['extent'] for c in group])
        print(f"  Group {i+1}: columns {start_col}-{end_col} (abs: {group[0]['col_abs']}-{group[-1]['col_abs']}), avg extent={avg_extent:.1f}px")

    # The first group is likely the calibration pulse
    if len(groups) > 0:
        cal_pulse_group = groups[0]
        cal_pulse_end_col = cal_pulse_group[-1]['col']
        cal_pulse_end_abs = cal_pulse_group[-1]['col_abs']

        print(f"\nCalibration pulse ends at:")
        print(f"  Relative to row: col = {cal_pulse_end_col}")
        print(f"  Absolute in image: x = {cal_pulse_end_abs}")
        print(f"  Offset from leftmost grid: {cal_pulse_end_abs - leftmost_grid_x} pixels")
        print(f"  In mm: {(cal_pulse_end_abs - leftmost_grid_x) / px_per_mm:.1f} mm")

        # Lead I should start a bit after the cal pulse
        lead_i_start_col = cal_pulse_end_col + 10  # 10 pixel buffer
        lead_i_start_abs = x_start + lead_i_start_col

        print(f"\nLead I should start at:")
        print(f"  Relative to row: col = {lead_i_start_col}")
        print(f"  Absolute in image: x = {lead_i_start_abs}")
        print(f"  Offset from leftmost grid: {lead_i_start_abs - leftmost_grid_x} pixels")

        # Visualize
        fig, axes = plt.subplots(2, 1, figsize=(18, 10))

        ax = axes[0]
        ax.imshow(cv2.cvtColor(row_image, cv2.COLOR_BGR2RGB))

        # Mark calibration pulse region
        for c in cal_pulse_group:
            ax.axvline(c['col'], color='red', alpha=0.3, linewidth=1)

        # Mark where Lead I should start
        ax.axvline(lead_i_start_col, color='green', linewidth=3, label=f'Lead I start (col={lead_i_start_col})')

        # Mark leftmost grid line position (relative to row)
        grid_rel = leftmost_grid_x - x_start
        if grid_rel >= 0:
            ax.axvline(grid_rel, color='yellow', linewidth=2, linestyle='--', label=f'Leftmost grid (col={grid_rel})')

        ax.set_title('Row 0 with Calibration Pulse Detection', fontweight='bold', fontsize=14)
        ax.legend()
        ax.set_xlabel('X (pixels, relative to row)')

        # Vertical extent plot
        ax = axes[1]
        extents = []
        for col in range(min(300, row_image.shape[1])):
            found = [c for c in cal_pulse_candidates if c['col'] == col]
            if found:
                extents.append(found[0]['extent'])
            else:
                extents.append(0)

        ax.plot(extents)
        ax.axvline(cal_pulse_end_col, color='red', linewidth=2, linestyle='--', label=f'Cal pulse end (col={cal_pulse_end_col})')
        ax.axvline(lead_i_start_col, color='green', linewidth=3, label=f'Lead I start (col={lead_i_start_col})')
        ax.set_title('Vertical Extent of Dark Pixels per Column', fontweight='bold', fontsize=12)
        ax.set_xlabel('Column (relative to row)')
        ax.set_ylabel('Vertical extent (pixels)')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        plt.savefig('outputs/find_cal_pulse_0003.png', dpi=150, bbox_inches='tight')
        print("\nSaved: outputs/find_cal_pulse_0003.png")

        # Store the offset for use
        with open('outputs/cal_pulse_offset_0003.txt', 'w') as f:
            f.write(f"{lead_i_start_col}\n")
        print(f"Saved Lead I start offset: {lead_i_start_col} pixels (relative to row start)")
