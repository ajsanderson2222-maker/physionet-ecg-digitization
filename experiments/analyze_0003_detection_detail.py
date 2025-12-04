#!/usr/bin/env python3
"""
Detailed analysis of what we're detecting vs what we should detect.
Examine pixel values in spike regions to understand the detection issue.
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


# Load images
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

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
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

height, width = lead_image.shape[:2]

print("=" * 70)
print("DETAILED DETECTION ANALYSIS")
print("=" * 70)
print()

# Load ground truth to identify where spikes should be
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:2562]

# Convert GT to pixel space for comparison
px_per_mv = px_per_mm * 10
gt_pixels = gt_signal * px_per_mv

# Find spike in GT (around sample 80-100 based on visual inspection)
spike_sample = np.argmax(gt_signal[:200])
print(f"GT spike at sample {spike_sample}: {gt_signal[spike_sample]:.4f} mV")
print()

# Map to image column (approximate)
# GT: 2562 samples over ~2.5 seconds = 1025 Hz
# Image: width={width} pixels over ~60mm = ~2.4 seconds at 25mm/s
column_per_sample = width / 2562
spike_column = int(spike_sample * column_per_sample)

print(f"Expected spike around column {spike_column} in image")
print()

# Analyze a window around the spike
window_start = max(0, spike_column - 10)
window_end = min(width, spike_column + 10)

print(f"Analyzing columns {window_start} to {window_end}:")
print()

# Different thresholds to test
thresholds = [60, 70, 80, 90, 100, 110, 120]

threshold_results = {}

for thresh in thresholds:
    detections = []
    for col in range(window_start, window_end):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < thresh) & (g < thresh) & (b < thresh)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]
            detections.append({
                'col': col,
                'count': len(positions),
                'min': np.min(positions),
                'max': np.max(positions),
                'median': np.median(positions),
                'spread': np.max(positions) - np.min(positions)
            })

    threshold_results[thresh] = detections

# Show results for threshold 90
print("=" * 70)
print(f"THRESHOLD=90 DETECTION IN SPIKE WINDOW:")
print("=" * 70)
print(f"{'Col':<6} {'Count':<8} {'Min':<6} {'Max':<6} {'Median':<8} {'Spread':<8} {'Signal (min)':<12} {'Signal (max)':<12}")
print("-" * 70)

for d in threshold_results[90]:
    signal_from_min = baseline_y - d['min']
    signal_from_max = baseline_y - d['max']
    print(f"{d['col']:<6} {d['count']:<8} {d['min']:<6.1f} {d['max']:<6.1f} {d['median']:<8.1f} {d['spread']:<8.1f} {signal_from_min:<12.1f} {signal_from_max:<12.1f}")

print()
print("=" * 70)
print("THRESHOLD COMPARISON AT SPIKE COLUMN:")
print("=" * 70)

# Find the column with maximum detection at threshold 90
spike_col_detected = max(threshold_results[90], key=lambda x: x['spread'])['col']
print(f"Analyzing column {spike_col_detected} (largest spread at threshold=90)")
print()

print(f"{'Thresh':<8} {'Count':<8} {'Min Y':<8} {'Max Y':<8} {'Spread':<8} {'Signal(min)':<12} {'Signal(max)':<12}")
print("-" * 70)

for thresh in thresholds:
    detections_at_col = [d for d in threshold_results[thresh] if d['col'] == spike_col_detected]
    if detections_at_col:
        d = detections_at_col[0]
        signal_from_min = baseline_y - d['min']
        signal_from_max = baseline_y - d['max']
        print(f"{thresh:<8} {d['count']:<8} {d['min']:<8.1f} {d['max']:<8.1f} {d['spread']:<8.1f} {signal_from_min:<12.1f} {signal_from_max:<12.1f}")
    else:
        print(f"{thresh:<8} {'NO DETECTION'}")

# Visualize RGB values in spike column
print()
print("=" * 70)
print(f"RGB VALUES IN COLUMN {spike_col_detected}:")
print("=" * 70)

column_bgr = lead_image[:, spike_col_detected, :]
b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]

# Find which pixels are detected at threshold 90
black_mask = (r < 90) & (g < 90) & (b < 90)
detected_indices = np.where(black_mask)[0]

print(f"DETECTED PIXELS (threshold 90): {len(detected_indices)} pixels")
print(f"{'Y pos':<8} {'R':<6} {'G':<6} {'B':<6} {'Max':<6}")
print("-" * 40)
for idx in detected_indices[:30]:  # Show first 30
    max_val = max(r[idx], g[idx], b[idx])
    print(f"{idx:<8} {r[idx]:<6} {g[idx]:<6} {b[idx]:<6} {max_val:<6}")

print()
print("DARKEST NON-DETECTED PIXELS:")
# Find the darkest pixels that are NOT detected
intensity = np.maximum(np.maximum(r, g), b)  # Use max of RGB as darkness metric
non_detected_mask = ~black_mask
non_detected_indices = np.where(non_detected_mask)[0]
darkest_non_detected = sorted(non_detected_indices, key=lambda i: intensity[i])[:20]

print(f"{'Y pos':<8} {'R':<6} {'G':<6} {'B':<6} {'Max':<6}")
print("-" * 40)
for idx in darkest_non_detected:
    max_val = max(r[idx], g[idx], b[idx])
    print(f"{idx:<8} {r[idx]:<6} {g[idx]:<6} {b[idx]:<6} {max_val:<6}")

print()
print("=" * 70)
print("OVERALL IMAGE STATISTICS")
print("=" * 70)

# Overall detection statistics
all_r, all_g, all_b = [], [], []
for col in range(width):
    column_bgr = lead_image[:, col, :]
    all_r.extend(column_bgr[:,0].tolist())
    all_g.extend(column_bgr[:,1].tolist())
    all_b.extend(column_bgr[:,2].tolist())

all_r = np.array(all_r)
all_g = np.array(all_g)
all_b = np.array(all_b)

print(f"RGB min values: R={np.min(all_r)}, G={np.min(all_g)}, B={np.min(all_b)}")
print(f"RGB 1st percentile: R={np.percentile(all_r, 1):.1f}, G={np.percentile(all_g, 1):.1f}, B={np.percentile(all_b, 1):.1f}")
print(f"RGB 5th percentile: R={np.percentile(all_r, 5):.1f}, G={np.percentile(all_g, 5):.1f}, B={np.percentile(all_b, 5):.1f}")

# Count pixels detected at different thresholds
for thresh in [60, 70, 80, 90, 100]:
    mask = (all_r < thresh) & (all_g < thresh) & (all_b < thresh)
    count = np.sum(mask)
    pct = 100.0 * count / len(all_r)
    print(f"Threshold {thresh}: {count} pixels ({pct:.3f}%)")
