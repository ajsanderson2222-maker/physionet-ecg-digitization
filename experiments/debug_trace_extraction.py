#!/usr/bin/env python3
"""
Debug trace extraction by overlaying detected points on image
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
from calibration_pulse_detector import crop_lead_after_pulse

# Load and process
test_record = "1457768453"
img_original = cv2.imread(f"data/train/{test_record}/{test_record}-0001.png")
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

# Skip perspective correction
corrected_original = img_original
updated_grid = grid_result

rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)
row_1 = rows[1]
leads = split_row_into_leads(row_1, corrected_original)
lead_ii = leads[0]

lead_image = lead_ii['image']
baseline_y = find_baseline(lead_image)

# Skip calibration pulse
lead_image_cropped, pulse_offset = crop_lead_after_pulse(lead_image, baseline_y, debug=False)
if pulse_offset > 0:
    baseline_y = find_baseline(lead_image_cropped)
    lead_image = lead_image_cropped

# Convert to grayscale
gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
height, width = gray.shape

print("="*80)
print("TRACE EXTRACTION DEBUG")
print("="*80)

# Extract trace positions using same method as signal extractor
trace_threshold = 120
trace_y = []
trace_x = []

for col in range(width):
    column = gray[:, col]
    dark_mask = column < trace_threshold

    if np.any(dark_mask):
        dark_positions = np.where(dark_mask)[0]

        if len(dark_positions) <= 5:
            signal_y = np.median(dark_positions)
        else:
            dark_values = column[dark_mask]
            weights = 255 - dark_values
            signal_y = np.average(dark_positions, weights=weights)

        trace_y.append(signal_y)
        trace_x.append(col)

trace_y = np.array(trace_y)
trace_x = np.array(trace_x)

# Calculate signal relative to baseline
signal_from_baseline = trace_y - baseline_y

print(f"\nImage: {width}×{height}")
print(f"Baseline: y={baseline_y:.1f}")
print(f"Detected points: {len(trace_x)}/{width}")

# Find anomalous detections
print(f"\nSignal statistics:")
print(f"  Min Y: {trace_y.min():.1f}")
print(f"  Max Y: {trace_y.max():.1f}")
print(f"  Range: {trace_y.max() - trace_y.min():.1f} pixels")

# Relative to baseline
print(f"\nRelative to baseline:")
print(f"  Max above: {signal_from_baseline.min():.1f} (negative Y is up)")
print(f"  Max below: {signal_from_baseline.max():.1f} (positive Y is down)")

# Find the anomalous valley
valley_threshold = baseline_y + 30  # More than 30 pixels below baseline
valley_cols = trace_x[signal_from_baseline > 30]
if len(valley_cols) > 0:
    print(f"\n⚠ Anomalous valley detected:")
    print(f"  Columns: {valley_cols[0]}-{valley_cols[-1]}")
    print(f"  Depth: {signal_from_baseline[signal_from_baseline > 30].max():.1f} pixels below baseline")

# Create visualization
fig, axes = plt.subplots(3, 1, figsize=(16, 12))

# 1. Original image with detected trace overlay
ax1 = axes[0]
ax1.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax1.plot(trace_x, trace_y, 'b-', linewidth=2, label='Detected trace', alpha=0.8)
ax1.axhline(y=baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')

# Highlight anomalous regions
if len(valley_cols) > 0:
    ax1.scatter(valley_cols, trace_y[signal_from_baseline > 30],
                c='orange', s=50, zorder=5, label='Anomalous valley')

ax1.set_title('ECG Image with Detected Trace Overlay', fontweight='bold', fontsize=14)
ax1.legend()
ax1.set_xlim(0, width)
ax1.set_ylim(height, 0)

# 2. Zoomed view of anomalous region
ax2 = axes[1]
if len(valley_cols) > 0:
    zoom_start = max(0, valley_cols[0] - 50)
    zoom_end = min(width, valley_cols[-1] + 50)

    zoom_img = lead_image[:, zoom_start:zoom_end]
    ax2.imshow(cv2.cvtColor(zoom_img, cv2.COLOR_BGR2RGB))

    # Overlay trace in zoomed region
    zoom_mask = (trace_x >= zoom_start) & (trace_x < zoom_end)
    zoom_x = trace_x[zoom_mask] - zoom_start
    zoom_y = trace_y[zoom_mask]

    ax2.plot(zoom_x, zoom_y, 'b-', linewidth=3, label='Detected trace')
    ax2.axhline(y=baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')

    ax2.set_title(f'Zoomed View: Columns {zoom_start}-{zoom_end}', fontweight='bold', fontsize=14)
    ax2.legend()
    ax2.set_ylim(height, 0)
else:
    ax2.text(0.5, 0.5, 'No anomalous valley detected',
             ha='center', va='center', transform=ax2.transAxes, fontsize=14)
    ax2.axis('off')

# 3. Signal amplitude plot
ax3 = axes[2]
time_axis = np.arange(len(trace_x)) / (8.0 * 25)  # px to seconds (8 px/mm, 25 mm/s)
ax3.plot(time_axis, signal_from_baseline, 'b-', linewidth=1.5)
ax3.axhline(y=0, color='red', linewidth=2, linestyle='--', label='Baseline')
ax3.set_title('Extracted Signal (Y offset from baseline)', fontweight='bold', fontsize=14)
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Pixels (positive = below baseline)')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Highlight anomalous regions
if len(valley_cols) > 0:
    valley_time_start = valley_cols[0] / (8.0 * 25)
    valley_time_end = valley_cols[-1] / (8.0 * 25)
    ax3.axvspan(valley_time_start, valley_time_end, alpha=0.3, color='orange',
                label='Anomalous valley')
    ax3.legend()

plt.tight_layout()
plt.savefig('outputs/trace_debug.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: outputs/trace_debug.png")

# Also check what's in the gray image at the valley location
if len(valley_cols) > 0:
    print(f"\nInspecting valley region (columns {valley_cols[0]}-{valley_cols[-1]}):")
    valley_col = valley_cols[len(valley_cols)//2]  # Middle of valley
    valley_column = gray[:, valley_col]

    dark_pixels = np.where(valley_column < trace_threshold)[0]
    print(f"  Column {valley_col}:")
    print(f"    Dark pixels (< {trace_threshold}): {len(dark_pixels)}")
    if len(dark_pixels) > 0:
        print(f"    Y range: {dark_pixels.min()}-{dark_pixels.max()}")
        print(f"    Detected Y: {trace_y[trace_x == valley_col][0]:.1f}")
        print(f"    Baseline Y: {baseline_y:.1f}")
        print(f"    Offset: {trace_y[trace_x == valley_col][0] - baseline_y:.1f}")

print("\n" + "="*80)
