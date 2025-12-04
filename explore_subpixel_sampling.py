#!/usr/bin/env python3
"""
Explore if we can extract higher-frequency information using:
1. Sub-pixel edge detection
2. Diagonal trace analysis
3. Anti-aliasing information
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

print("=" * 70)
print("EXPLORING SUB-PIXEL SAMPLING POSSIBILITIES")
print("=" * 70)
print()

height, width = lead_image.shape[:2]

# Idea 1: Can we use edge detection for sub-pixel accuracy?
gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)

# Apply edge detection
edges = cv2.Canny(gray, 50, 150)

print("1. EDGE DETECTION ANALYSIS")
print(f"   Image size: {width} × {height}")
print(f"   Total edge pixels: {np.sum(edges > 0)}")
print(f"   Average edges per column: {np.sum(edges > 0) / width:.1f}")
print()

# Idea 2: Look at diagonal movement - does the trace slope give us timing info?
print("2. DIAGONAL TRACE ANALYSIS")

# Sample a region
sample_start = 100
sample_end = 150
sample_region = lead_image[:, sample_start:sample_end]

# For each column, find the trace position
trace_positions = []
for col in range(sample_region.shape[1]):
    column_bgr = sample_region[:, col, :]
    b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        trace_positions.append(np.median(np.where(black_mask)[0]))
    else:
        trace_positions.append(np.nan)

trace_positions = np.array(trace_positions)
valid = ~np.isnan(trace_positions)
if np.sum(valid) > 2:
    trace_positions[~valid] = np.interp(np.where(~valid)[0], np.where(valid)[0], trace_positions[valid])

# Calculate slope (dy/dx)
slopes = np.diff(trace_positions)
print(f"   Sample region: columns {sample_start}-{sample_end}")
print(f"   Mean slope: {np.mean(slopes):.3f} pixels/column")
print(f"   Max slope: {np.max(np.abs(slopes)):.3f} pixels/column")
print(f"   Slope std: {np.std(slopes):.3f}")
print()

# Idea 3: Anti-aliasing - can grayscale values give sub-pixel position?
print("3. ANTI-ALIASING / GRAYSCALE ANALYSIS")

# Look at a single column with a diagonal trace
test_col = 120
column_bgr = lead_image[:, test_col, :]
column_gray = gray[:, test_col]

# Find the trace region
b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]
black_mask = (r < 40) & (g < 40) & (b < 40)

if np.any(black_mask):
    black_positions = np.where(black_mask)[0]
    trace_center = int(np.median(black_positions))

    # Look at grayscale values near the trace
    window_start = max(0, trace_center - 10)
    window_end = min(height, trace_center + 11)

    gray_window = column_gray[window_start:window_end]

    print(f"   Column {test_col}, trace center at y={trace_center}")
    print(f"   Grayscale values near trace:")
    for i, val in enumerate(gray_window):
        y_pos = window_start + i
        marker = " <-- TRACE" if y_pos in black_positions else ""
        print(f"      y={y_pos:3d}: gray={val:3d}{marker}")
print()

# Idea 4: Can we oversample by looking at fractional pixel positions?
print("4. SUB-PIXEL CENTROID EXTRACTION")

# For columns with thick traces, compute weighted centroid with sub-pixel precision
subpixel_positions = []

for col in range(width):
    column_bgr = lead_image[:, col, :]
    b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]

    # Use slightly relaxed threshold to include anti-aliased pixels
    black_mask = (r < 60) & (g < 60) & (b < 60)

    if np.any(black_mask):
        black_positions = np.where(black_mask)[0]

        # Skip text
        if len(black_positions) > 20:
            subpixel_positions.append(np.nan)
            continue

        # Compute weighted centroid using darkness
        brightness = (r[black_mask] + g[black_mask] + b[black_mask]) / 3.0
        weights = 255 - brightness

        # This gives us sub-pixel position (fractional y-coordinate)
        centroid_y = np.average(black_positions, weights=weights)
        subpixel_positions.append(baseline_y - centroid_y)
    else:
        subpixel_positions.append(np.nan)

subpixel_positions = np.array(subpixel_positions)

# How much precision do we get?
valid_mask = ~np.isnan(subpixel_positions)
if np.sum(valid_mask) > 10:
    # Look at fractional parts
    fractional_parts = subpixel_positions[valid_mask] - np.floor(subpixel_positions[valid_mask])

    print(f"   Extracted {np.sum(valid_mask)} positions with sub-pixel precision")
    print(f"   Fractional part statistics:")
    print(f"      Mean: {np.mean(fractional_parts):.3f}")
    print(f"      Std:  {np.std(fractional_parts):.3f}")
    print(f"      Unique fractional values: {len(np.unique(np.round(fractional_parts, 2)))}")
    print()

print("=" * 70)
print("CONCLUSION")
print("=" * 70)
print()
print("The fundamental limitation is HORIZONTAL resolution, not vertical.")
print()
print(f"We have {width} pixel columns representing 2.4 seconds.")
print(f"This gives us spatial sampling at {width/2.4:.1f} Hz.")
print()
print("To sample at 1025 Hz, we'd need ~2460 pixel columns.")
print("We only have {width} columns.")
print()
print("Possible workarounds:")
print("  1. Sub-pixel Y positioning: ✓ Already doing this (centroid)")
print("  2. Diagonal interpolation: Limited help (trace mostly horizontal)")
print("  3. Anti-aliasing analysis: Trace is too thin (threshold=40)")
print("  4. Edge detection: Doesn't create new X samples")
print()
print("VERDICT: We're fundamentally limited by horizontal pixel resolution.")
print("         The 'missing spikes' are below our Nyquist frequency.")
