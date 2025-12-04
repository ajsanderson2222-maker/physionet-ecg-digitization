#!/usr/bin/env python3
"""
Visualize exactly where and why we're missing spikes
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate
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

# Resample
mm_per_pixel = 1.0 / px_per_mm
mm_total = len(signal_mv_raw) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * 1025)

x_old = np.linspace(0, 1, len(signal_mv_raw))
x_new = np.linspace(0, 1, samples_from_image)
interp_func = interpolate.interp1d(x_old, signal_mv_raw, kind='cubic',
                                   bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_new)

# Pad
target_samples = 2562
if len(signal_resampled) < target_samples:
    pad_length = target_samples - len(signal_resampled)
    signal_padded = np.pad(signal_resampled, (0, pad_length), mode='edge')
else:
    signal_padded = signal_resampled[:target_samples]

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:target_samples]

# Create time arrays
time_pixels = np.arange(len(signal_mv_raw)) / len(signal_mv_raw) * seconds_total
time_final = np.arange(target_samples) / 1025

# Find regions with biggest discrepancies
errors = np.abs(signal_padded - gt_signal)
# Look at first 2.4s (before padding)
valid_samples = samples_from_image
errors_valid = errors[:valid_samples]

# Find top error regions
window_size = 50  # ~50ms window
max_error_regions = []
for i in range(0, len(errors_valid) - window_size, window_size):
    window_error = np.mean(errors_valid[i:i+window_size])
    max_error_regions.append((i, window_error))

max_error_regions.sort(key=lambda x: x[1], reverse=True)

print("=" * 70)
print("TOP 5 WORST ERROR REGIONS")
print("=" * 70)
for i, (idx, error) in enumerate(max_error_regions[:5]):
    time_start = idx / 1025
    time_end = (idx + window_size) / 1025
    print(f"{i+1}. Time: {time_start:.3f}-{time_end:.3f}s, Avg error: {error:.4f} mV")

# Visualize multiple regions
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.25)

# Pick 3 interesting time windows
time_windows = [
    (0.35, 0.55, "Region 1"),  # Around where missing_spikes.png shows issues
    (0.7, 0.9, "Region 2"),
    (1.2, 1.4, "Region 3"),
]

for row_idx, (t_start, t_end, title) in enumerate(time_windows):
    # Left: Final comparison
    ax_left = fig.add_subplot(gs[row_idx, 0])

    idx_start = int(t_start * 1025)
    idx_end = int(t_end * 1025)

    ax_left.plot(time_final[idx_start:idx_end], signal_padded[idx_start:idx_end],
                 'b-', linewidth=2, label='Extracted (resampled)')
    ax_left.plot(time_final[idx_start:idx_end], gt_signal[idx_start:idx_end],
                 'r--', linewidth=1.5, alpha=0.8, label='Ground truth')

    error_here = np.mean(np.abs(signal_padded[idx_start:idx_end] - gt_signal[idx_start:idx_end]))
    ax_left.set_title(f'{title}: Final vs GT (avg error={error_here:.4f} mV)', fontweight='bold')
    ax_left.set_xlabel('Time (s)')
    ax_left.set_ylabel('Amplitude (mV)')
    ax_left.grid(True, alpha=0.3)
    ax_left.legend()
    ax_left.set_xlim(t_start, t_end)

    # Right: Raw pixels overlaid
    ax_right = fig.add_subplot(gs[row_idx, 1])

    # Which pixels correspond to this time range?
    pixel_start = int(t_start / seconds_total * len(signal_mv_raw))
    pixel_end = int(t_end / seconds_total * len(signal_mv_raw))

    # Plot ground truth
    ax_right.plot(time_final[idx_start:idx_end], gt_signal[idx_start:idx_end],
                  'r-', linewidth=1.5, alpha=0.7, label='Ground truth (1025Hz)')

    # Overlay raw pixel measurements
    ax_right.plot(time_pixels[pixel_start:pixel_end], signal_mv_raw[pixel_start:pixel_end],
                  'bo', markersize=8, label=f'Raw pixels ({pixel_end-pixel_start} points)')

    # Show interpolation
    ax_right.plot(time_pixels[pixel_start:pixel_end], signal_mv_raw[pixel_start:pixel_end],
                  'b--', linewidth=1, alpha=0.3)

    ax_right.set_title(f'{title}: Raw Pixels vs GT', fontweight='bold')
    ax_right.set_xlabel('Time (s)')
    ax_right.set_ylabel('Amplitude (mV)')
    ax_right.grid(True, alpha=0.3)
    ax_right.legend()
    ax_right.set_xlim(t_start, t_end)

# Bottom row: Error analysis
ax_bottom = fig.add_subplot(gs[3, :])
ax_bottom.plot(time_final[:valid_samples], errors_valid, 'k-', linewidth=1, alpha=0.5)
ax_bottom.fill_between(time_final[:valid_samples], 0, errors_valid, alpha=0.3)
ax_bottom.set_title('Absolute Error Over Time', fontweight='bold', fontsize=12)
ax_bottom.set_xlabel('Time (s)')
ax_bottom.set_ylabel('|Error| (mV)')
ax_bottom.grid(True, alpha=0.3)
ax_bottom.set_xlim(0, seconds_total)

# Mark the regions we're showing above
for t_start, t_end, title in time_windows:
    ax_bottom.axvspan(t_start, t_end, alpha=0.2, color='yellow')

plt.savefig('outputs/spike_issue_analysis.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/spike_issue_analysis.png")
print()
print("This shows:")
print("  - Left column: Final resampled signal vs ground truth")
print("  - Right column: Raw pixel measurements (blue dots) vs ground truth")
print("  - Bottom: Error over time (yellow = regions shown above)")
