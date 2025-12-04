#!/usr/bin/env python3
"""
Check if there's a timing offset between our extraction and ground truth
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

# Extract raw
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

# Load GT
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal_full = df['I'].dropna().values[:2562]

# Downsample GT
downsample_factor = 5
gt_decimated = sp_signal.decimate(gt_signal_full, downsample_factor, ftype='iir')
gt_decimated = gt_decimated[:len(signal_mv_raw)]

# Calculate cross-correlation to find time offset
# Normalize signals first
signal_norm = (signal_mv_raw - np.mean(signal_mv_raw)) / np.std(signal_mv_raw)
gt_norm = (gt_decimated - np.mean(gt_decimated)) / np.std(gt_decimated)

correlation = sp_signal.correlate(gt_norm, signal_norm, mode='full')
lags = sp_signal.correlation_lags(len(gt_norm), len(signal_norm), mode='full')

# Find peak correlation
max_corr_idx = np.argmax(correlation)
best_lag = lags[max_corr_idx]
best_corr = correlation[max_corr_idx] / len(signal_norm)  # Normalize

print("=" * 70)
print("TIMING ALIGNMENT ANALYSIS")
print("=" * 70)
print()
print(f"Best lag: {best_lag} samples")
print(f"Best correlation: {best_corr:.6f}")
print()

# Convert lag to time
mm_per_pixel = 1.0 / px_per_mm
seconds_per_sample = (mm_per_pixel / 25.0)
time_offset = best_lag * seconds_per_sample

print(f"Time offset: {time_offset:.3f} seconds")
print(f"            ({abs(best_lag) * mm_per_pixel:.1f} mm on paper)")
print()

# Apply the shift and compare
if best_lag > 0:
    # GT needs to shift right (our signal is ahead)
    signal_aligned = signal_mv_raw[:-best_lag] if best_lag < len(signal_mv_raw) else signal_mv_raw
    gt_aligned = gt_decimated[best_lag:]
else:
    # GT needs to shift left (our signal is behind)
    signal_aligned = signal_mv_raw[abs(best_lag):]
    gt_aligned = gt_decimated[:len(signal_mv_raw) - abs(best_lag)]

# Make them same length
min_len = min(len(signal_aligned), len(gt_aligned))
signal_aligned = signal_aligned[:min_len]
gt_aligned = gt_aligned[:min_len]

# Recalculate correlation after alignment
corr_aligned = np.corrcoef(signal_aligned, gt_aligned)[0, 1]
rmse_aligned = np.sqrt(np.mean((signal_aligned - gt_aligned) ** 2))

print("After time alignment:")
print(f"  Correlation: {corr_aligned:.6f}")
print(f"  RMSE: {rmse_aligned:.6f} mV")
print()

# Visualize
fig, axes = plt.subplots(3, 1, figsize=(18, 12))

mm_per_pixel = 1.0 / px_per_mm
seconds_total = len(signal_mv_raw) * mm_per_pixel / 25.0
time_raw = np.linspace(0, seconds_total, len(signal_mv_raw))

# 1. Before alignment
ax = axes[0]
ax.plot(time_raw, signal_mv_raw, 'b-', linewidth=2, label='Our extraction', alpha=0.7)
ax.plot(time_raw[:len(gt_decimated)], gt_decimated, 'r--', linewidth=2, label='GT decimated', alpha=0.7)
ax.set_title(f'BEFORE Alignment (Corr={np.corrcoef(signal_mv_raw, gt_decimated)[0,1]:.3f})', fontweight='bold', fontsize=14)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 1.0)

# 2. After alignment
ax = axes[1]
time_aligned = np.linspace(0, min_len * seconds_total / len(signal_mv_raw), min_len)
ax.plot(time_aligned, signal_aligned, 'b-', linewidth=2, label='Our extraction (shifted)', alpha=0.7)
ax.plot(time_aligned, gt_aligned, 'r--', linewidth=2, label='GT decimated (shifted)', alpha=0.7)
ax.set_title(f'AFTER Alignment (Corr={corr_aligned:.3f}, lag={best_lag} samples)', fontweight='bold', fontsize=14)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 1.0)

# 3. Cross-correlation function
ax = axes[2]
time_lags = lags * seconds_per_sample
ax.plot(time_lags, correlation / len(signal_norm), 'k-', linewidth=1)
ax.axvline(time_offset, color='red', linestyle='--', linewidth=2, label=f'Best lag: {time_offset:.3f}s')
ax.set_title('Cross-Correlation vs Time Lag', fontweight='bold', fontsize=12)
ax.set_xlabel('Time lag (s)')
ax.set_ylabel('Normalized correlation')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(-0.5, 0.5)

plt.tight_layout()
plt.savefig('outputs/timing_alignment_analysis.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/timing_alignment_analysis.png")
print()
print("=" * 70)
if corr_aligned > 0.9:
    print("CONCLUSION: After proper time alignment, correlation is GOOD!")
    print("→ We ARE extracting spikes correctly")
    print("→ Issue is timing/alignment, not missing features")
else:
    print("CONCLUSION: Even after time alignment, correlation is poor")
    print("→ We're genuinely missing features from the image")
