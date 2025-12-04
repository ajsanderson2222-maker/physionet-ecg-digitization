#!/usr/bin/env python3
"""
Check if spikes are present in raw pixel extraction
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
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline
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

# Extract raw signal
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

# Calculate differences (spikes should show as large differences)
diffs = np.abs(np.diff(signal_mv_raw))
print(f"Raw signal: {len(signal_mv_raw)} pixels")
print(f"Max adjacent difference: {np.max(diffs):.4f} mV")
print(f"Mean adjacent difference: {np.mean(diffs):.4f} mV")
print(f"95th percentile diff: {np.percentile(diffs, 95):.4f} mV")
print()

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:2562]

# Calculate ground truth differences
gt_diffs = np.abs(np.diff(gt_signal))
print(f"Ground truth: {len(gt_signal)} samples")
print(f"Max adjacent difference: {np.max(gt_diffs):.4f} mV")
print(f"Mean adjacent difference: {np.mean(gt_diffs):.4f} mV")
print(f"95th percentile diff: {np.percentile(gt_diffs, 95):.4f} mV")
print()

# Look at a region with spikes (around 0.5-0.6s based on missing_spikes.png)
# In pixel space: 0.5s to 0.6s
mm_per_pixel = 1.0 / px_per_mm
seconds_per_pixel = (mm_per_pixel / 25.0)
pixels_per_second = 1.0 / seconds_per_pixel

start_pixel = int(0.5 * pixels_per_second)
end_pixel = int(0.6 * pixels_per_second)

print(f"Looking at region: {start_pixel} to {end_pixel} pixels (0.5-0.6s)")
print(f"This is {end_pixel - start_pixel} pixels")

region_signal = signal_mv_raw[start_pixel:end_pixel]
region_diffs = np.abs(np.diff(region_signal))

print(f"Region max diff: {np.max(region_diffs):.4f} mV")
print(f"Region has {np.sum(region_diffs > 0.05)} large jumps (>0.05 mV)")
print()

# Compare to ground truth in same region
gt_start = int(0.5 * 1025)
gt_end = int(0.6 * 1025)
gt_region = gt_signal[gt_start:gt_end]
gt_region_diffs = np.abs(np.diff(gt_region))

print(f"GT region max diff: {np.max(gt_region_diffs):.4f} mV")
print(f"GT region has {np.sum(gt_region_diffs > 0.05)} large jumps (>0.05 mV)")
print()

# Visualize the raw pixel data vs ground truth
fig, axes = plt.subplots(3, 1, figsize=(16, 10))

# 1. Full comparison
ax = axes[0]
time_pixels = np.arange(len(signal_mv_raw)) * seconds_per_pixel
time_gt = np.arange(len(gt_signal)) / 1025

ax.plot(time_pixels, signal_mv_raw, 'b.-', markersize=3, linewidth=1, label='Raw extracted (pixels)')
ax.plot(time_gt, gt_signal, 'r-', linewidth=1, alpha=0.5, label='Ground truth (resampled)')
ax.set_title('Full Signal: Raw Pixels vs Ground Truth', fontweight='bold', fontsize=14)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 2.5)

# 2. Spike region closeup
ax = axes[1]
ax.plot(time_pixels[start_pixel:end_pixel], region_signal, 'b.-', markersize=5, linewidth=2, label='Raw pixels')
ax.plot(time_gt[gt_start:gt_end], gt_region, 'r-', linewidth=2, alpha=0.7, label='Ground truth')
ax.set_title('Spike Region (0.5-0.6s): Are spikes in raw pixels?', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0.5, 0.6)

# 3. Show the lead image in that region
ax = axes[2]
# Convert pixel range to image columns
ax.imshow(cv2.cvtColor(lead_image[:, start_pixel:end_pixel], cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax.set_title(f'Lead Image (pixels {start_pixel}-{end_pixel})', fontweight='bold', fontsize=12)
ax.set_xlabel('X (pixels)')
ax.legend()

plt.tight_layout()
plt.savefig('outputs/raw_pixel_spike_analysis.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/raw_pixel_spike_analysis.png")
