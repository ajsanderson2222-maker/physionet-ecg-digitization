#!/usr/bin/env python3
"""
Compare raw 481-sample extraction directly against downsampled ground truth
to see if spikes are captured before upsampling
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal as sp_signal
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

# Extract raw signal (481 samples)
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal_full = df['I'].dropna().values[:2562]

# Downsample ground truth to match our resolution (481 samples)
# Use proper decimation to avoid aliasing
downsample_factor = len(gt_signal_full) // len(signal_mv_raw)
print(f"Ground truth: {len(gt_signal_full)} samples")
print(f"Our extraction: {len(signal_mv_raw)} samples")
print(f"Downsample factor: {downsample_factor}x")
print()

# Method 1: Decimate (anti-alias filter + downsample)
gt_decimated = sp_signal.decimate(gt_signal_full, downsample_factor, ftype='iir')
gt_decimated = gt_decimated[:len(signal_mv_raw)]  # Trim to exact length

# Method 2: Simple average pooling
gt_pooled = gt_signal_full[:len(signal_mv_raw) * downsample_factor].reshape(-1, downsample_factor).mean(axis=1)

# Compare
corr_decimated = np.corrcoef(signal_mv_raw, gt_decimated)[0, 1]
rmse_decimated = np.sqrt(np.mean((signal_mv_raw - gt_decimated) ** 2))

corr_pooled = np.corrcoef(signal_mv_raw, gt_pooled)[0, 1]
rmse_pooled = np.sqrt(np.mean((signal_mv_raw - gt_pooled) ** 2))

print("=" * 70)
print("RAW EXTRACTION vs DOWNSAMPLED GROUND TRUTH")
print("=" * 70)
print()
print("Method 1: Decimated GT (with anti-aliasing)")
print(f"  Correlation: {corr_decimated:.6f}")
print(f"  RMSE: {rmse_decimated:.6f} mV")
print()
print("Method 2: Average-pooled GT")
print(f"  Correlation: {corr_pooled:.6f}")
print(f"  RMSE: {rmse_pooled:.6f} mV")
print()

# Visualize
fig, axes = plt.subplots(3, 1, figsize=(18, 10))

# Calculate time arrays
mm_per_pixel = 1.0 / px_per_mm
seconds_total = len(signal_mv_raw) * mm_per_pixel / 25.0
time_raw = np.linspace(0, seconds_total, len(signal_mv_raw))

# 1. Full comparison
ax = axes[0]
ax.plot(time_raw, signal_mv_raw, 'b.-', markersize=3, linewidth=1.5, label='Our extraction (481 samples)', alpha=0.8)
ax.plot(time_raw, gt_decimated, 'r.-', markersize=3, linewidth=1.5, label='GT decimated to 481', alpha=0.8)
ax.set_title('Raw Extraction vs Decimated Ground Truth', fontweight='bold', fontsize=14)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, seconds_total)

# 2. Closeup region 1 (where user sees missing spikes)
ax = axes[1]
start_idx = int(0.4 * len(signal_mv_raw) / seconds_total)
end_idx = int(0.7 * len(signal_mv_raw) / seconds_total)
ax.plot(time_raw[start_idx:end_idx], signal_mv_raw[start_idx:end_idx], 'b.-', markersize=5, linewidth=2, label='Our extraction')
ax.plot(time_raw[start_idx:end_idx], gt_decimated[start_idx:end_idx], 'r.-', markersize=5, linewidth=2, label='GT decimated')
ax.set_title(f'Closeup: 0.4-0.7s (Corr={corr_decimated:.4f})', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()

# 3. Difference signal
ax = axes[2]
diff = signal_mv_raw - gt_decimated
ax.plot(time_raw, diff, 'k-', linewidth=1, alpha=0.7)
ax.fill_between(time_raw, 0, diff, alpha=0.3)
ax.axhline(0, color='red', linestyle='--', linewidth=1)
ax.set_title('Difference (Our - GT decimated)', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude difference (mV)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/raw_vs_decimated_gt.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/raw_vs_decimated_gt.png")
print()
print("=" * 70)
print("CONCLUSION")
print("=" * 70)
print()
print("If correlation at raw resolution is high (>0.95), then:")
print("  → We ARE capturing the spikes correctly from the image")
print("  → The issue is that GT has higher frequency content")
print("  → That content was never printed/scanned (printer/scanner bandwidth)")
print()
print("If correlation at raw resolution is low (<0.90), then:")
print("  → We're missing spikes that ARE visible in the image")
print("  → Need better extraction method")
