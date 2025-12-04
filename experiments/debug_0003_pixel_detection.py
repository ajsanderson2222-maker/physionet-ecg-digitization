#!/usr/bin/env python3
"""
Visualize what pixels are being detected in -0003 at different thresholds
Compare to understand why visual quality looks good but SNR is 6.90 dB
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline


def extract_lead_with_offset(row_data, image, px_per_mm, leftmost_grid_x, offset_mm):
    """Extract Lead I with configurable offset from grid line"""
    y_start = row_data['y_start']
    y_end = row_data['y_end']
    x_start = row_data['x_start']
    x_end = row_data['x_end']

    row_image = image[y_start:y_end, x_start:x_end]
    row_width = x_end - x_start

    grid_offset = leftmost_grid_x - x_start
    cal_offset = int(offset_mm * px_per_mm)
    lead_width = int(60 * px_per_mm)

    lead_x_start_rel = grid_offset + cal_offset
    lead_x_end_rel = grid_offset + cal_offset + lead_width

    lead_x_start_rel = max(0, min(lead_x_start_rel, row_width))
    lead_x_end_rel = max(0, min(lead_x_end_rel, row_width))

    lead_image = row_image[:, lead_x_start_rel:lead_x_end_rel]
    return lead_image


# Load -0003
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

# Find leftmost grid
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

rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
px_per_mm = img.shape[1] / 280.0

lead_image = extract_lead_with_offset(rows[0], img, px_per_mm, leftmost_grid_x, 15)

print("=" * 70)
print("ANALYZING PIXEL DETECTION IN -0003")
print("=" * 70)
print(f"Lead image: {lead_image.shape[1]} x {lead_image.shape[0]}")
print()

baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)
print(f"Baseline: y={baseline_y:.1f}")
print()

# Analyze pixel values in the trace region
# Sample a column that has the trace (around middle)
sample_col = lead_image.shape[1] // 2
sample_column = lead_image[:, sample_col, :]

b_col = sample_column[:, 0]
g_col = sample_column[:, 1]
r_col = sample_column[:, 2]

# Find darkest pixels
brightness = r_col.astype(np.int32) + g_col.astype(np.int32) + b_col.astype(np.int32)
darkest_10pct = np.percentile(brightness, 10)

print(f"Sample column {sample_col}:")
print(f"  Darkest 10% brightness threshold: {darkest_10pct:.0f}")
dark_pixels_mask = brightness <= darkest_10pct
if np.any(dark_pixels_mask):
    dark_r = r_col[dark_pixels_mask]
    dark_g = g_col[dark_pixels_mask]
    dark_b = b_col[dark_pixels_mask]
    print(f"  Dark pixel RGB: R={dark_r.mean():.1f}, G={dark_g.mean():.1f}, B={dark_b.mean():.1f}")
print()

# Test different thresholds and visualize detected pixels
thresholds = [60, 70, 80, 90, 100]

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
axes = axes.flatten()

for idx, thresh in enumerate(thresholds):
    if idx >= len(axes):
        break

    ax = axes[idx]

    # Create mask
    b, g, r = lead_image[:,:,0], lead_image[:,:,1], lead_image[:,:,2]
    detected_mask = (r < thresh) & (g < thresh) & (b < thresh)

    # Count detected pixels
    total_detected = np.sum(detected_mask)
    pct = 100 * total_detected / (lead_image.shape[0] * lead_image.shape[1])

    # Count columns with >20 pixels (would be filtered as text)
    filtered_cols = 0
    for col in range(lead_image.shape[1]):
        col_mask = detected_mask[:, col]
        if np.sum(col_mask) > 20:
            filtered_cols += 1

    # Create visualization
    display = cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB).copy()

    # Overlay detected pixels in green
    overlay = display.copy()
    overlay[detected_mask] = [0, 255, 0]
    display = cv2.addWeighted(display, 0.6, overlay, 0.4, 0)

    ax.imshow(display)
    ax.axhline(baseline_y, color='red', linewidth=1, linestyle='--', alpha=0.7)
    ax.set_title(f'Threshold < {thresh}\n{total_detected} pixels ({pct:.2f}%), {filtered_cols} cols filtered',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('X (pixels)')

# Last subplot: comparison of detected pixel counts per column
ax = axes[-1]

for thresh in [60, 70, 80, 90]:
    b, g, r = lead_image[:,:,0], lead_image[:,:,1], lead_image[:,:,2]
    detected_mask = (r < thresh) & (g < thresh) & (b < thresh)

    col_counts = []
    for col in range(lead_image.shape[1]):
        col_mask = detected_mask[:, col]
        col_counts.append(np.sum(col_mask))

    ax.plot(col_counts, label=f'thresh < {thresh}', alpha=0.7)

ax.axhline(20, color='red', linestyle='--', linewidth=2, label='Text filter (>20)')
ax.set_xlabel('Column')
ax.set_ylabel('Detected pixels per column')
ax.set_title('Detected Pixels Per Column', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 50)

plt.tight_layout()
plt.savefig('outputs/debug_0003_pixel_detection.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/debug_0003_pixel_detection.png")
print()

# Also check actual SNR contribution
# Load GT and compute error breakdown
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

# Extract with threshold 90
from scipy import interpolate

def extract_signal_with_threshold(lead_image, baseline_y, threshold):
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]
            if len(positions) > 20:
                signal_trace[col] = np.nan
                continue
            signal_y = np.median(positions)
            signal_trace[col] = baseline_y - signal_y
        else:
            signal_trace[col] = np.nan

    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )
    return signal_trace

signal_pixels = extract_signal_with_threshold(lead_image, baseline_y, 90)
px_per_mv = px_per_mm * 10
signal_mv = signal_pixels / px_per_mv

mm_per_pixel = 1.0 / px_per_mm
mm_total = len(signal_mv) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * 1025)

x_old = np.linspace(0, 1, len(signal_mv))
x_new = np.linspace(0, 1, samples_from_image)
interp_func = interpolate.interp1d(x_old, signal_mv, kind='cubic', bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_new)

if len(signal_resampled) < target_samples:
    signal_padded = np.pad(signal_resampled, (0, target_samples - len(signal_resampled)), mode='edge')
else:
    signal_padded = signal_resampled[:target_samples]

# Compute error statistics
error = signal_padded - gt_signal
abs_error = np.abs(error)

print("ERROR ANALYSIS:")
print(f"  Mean error: {np.mean(error):.4f} mV")
print(f"  Mean absolute error: {np.mean(abs_error):.4f} mV")
print(f"  Max error: {np.max(abs_error):.4f} mV")
print(f"  Std error: {np.std(error):.4f} mV")
print()
print(f"  90th percentile error: {np.percentile(abs_error, 90):.4f} mV")
print(f"  95th percentile error: {np.percentile(abs_error, 95):.4f} mV")
print(f"  99th percentile error: {np.percentile(abs_error, 99):.4f} mV")
