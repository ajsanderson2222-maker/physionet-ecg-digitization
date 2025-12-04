#!/usr/bin/env python3
"""
Diagnose where we're losing the rapid spikes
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

# Extract raw signal (in pixels)
signal_pixels = extract_signal_column_min(lead_image, baseline_y)

# Convert to mV
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

print(f"Raw extracted signal: {len(signal_mv_raw)} samples (pixels)")
print(f"Raw range: [{signal_mv_raw.min():.3f}, {signal_mv_raw.max():.3f}] mV")
print()

# Calculate time mapping
mm_per_pixel = 1.0 / px_per_mm
mm_total = len(signal_mv_raw) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * 1025)

print(f"Image represents: {mm_total:.1f}mm = {seconds_total:.3f}s = {samples_from_image} samples at 1025Hz")
print(f"Need to resample from {len(signal_mv_raw)} pixels to {samples_from_image} samples")
print(f"Upsampling ratio: {samples_from_image / len(signal_mv_raw):.2f}x")
print()

# Test different resampling methods
methods = {
    'linear': 'linear',
    'cubic': 'cubic',
    'quadratic': 'quadratic',
    'nearest': 'nearest'
}

# Load ground truth for comparison
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

# Create time arrays
time_pixels = np.arange(len(signal_mv_raw)) / len(signal_mv_raw) * seconds_total
time_resampled = np.arange(samples_from_image) / 1025
time_gt = np.arange(target_samples) / 1025

fig, axes = plt.subplots(5, 1, figsize=(18, 14))

# 1. Raw extracted signal
ax = axes[0]
ax.plot(time_pixels, signal_mv_raw, 'b.-', linewidth=1, markersize=2, label='Raw extracted (in pixels)')
ax.set_title('Raw Extracted Signal (pixel-by-pixel)', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0.4, 0.8)

# 2. Ground truth (same time window)
ax = axes[1]
gt_start = int(0.4 * 1025)
gt_end = int(0.8 * 1025)
ax.plot(time_gt[gt_start:gt_end], gt_signal[gt_start:gt_end], 'r.-', linewidth=1, markersize=2, label='Ground truth')
ax.set_title('Ground Truth Signal (0.4-0.8s)', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0.4, 0.8)

# 3-5: Compare resampling methods
for i, (method_name, method) in enumerate(list(methods.items())[:3]):
    ax = axes[i+2]

    # Resample
    x_old = np.linspace(0, 1, len(signal_mv_raw))
    x_new = np.linspace(0, 1, samples_from_image)

    if method == 'nearest':
        interp_func = interpolate.interp1d(x_old, signal_mv_raw, kind='nearest',
                                           bounds_error=False, fill_value='extrapolate')
    else:
        interp_func = interpolate.interp1d(x_old, signal_mv_raw, kind=method,
                                           bounds_error=False, fill_value='extrapolate')

    signal_resampled = interp_func(x_new)

    # Pad
    if len(signal_resampled) < target_samples:
        pad_length = target_samples - len(signal_resampled)
        signal_padded = np.pad(signal_resampled, (0, pad_length), mode='edge')
    else:
        signal_padded = signal_resampled[:target_samples]

    # Plot comparison
    start_idx = int(0.4 * 1025)
    end_idx = int(0.8 * 1025)

    ax.plot(time_gt[start_idx:end_idx], signal_padded[start_idx:end_idx], 'b-', linewidth=1.5, label=f'Extracted ({method_name})')
    ax.plot(time_gt[start_idx:end_idx], gt_signal[start_idx:end_idx], 'r--', linewidth=1, alpha=0.7, label='Ground truth')

    # Calculate correlation for this window
    corr = np.corrcoef(signal_padded[start_idx:end_idx], gt_signal[start_idx:end_idx])[0, 1]

    ax.set_title(f'Resampled with {method_name} (Corr={corr:.4f})', fontweight='bold', fontsize=12)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (mV)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim(0.4, 0.8)

plt.tight_layout()
plt.savefig('outputs/resampling_comparison.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/resampling_comparison.png")

# Frequency analysis
print("\n" + "=" * 70)
print("FREQUENCY ANALYSIS")
print("=" * 70)

# Look at the raw pixel data - what's the Nyquist frequency?
pixel_sample_rate = 1.0 / (mm_per_pixel / 25.0)  # samples per second
print(f"Pixel sampling rate: {pixel_sample_rate:.1f} Hz")
print(f"Nyquist frequency (pixels): {pixel_sample_rate/2:.1f} Hz")
print(f"Target sampling rate: 1025 Hz")
print(f"Nyquist frequency (target): {1025/2:.1f} Hz")
print()

# Check ground truth frequency content
from scipy.fft import fft, fftfreq
gt_fft = np.abs(fft(gt_signal[:samples_from_image]))
freqs = fftfreq(samples_from_image, 1/1025)
positive_freqs = freqs[:len(freqs)//2]
positive_fft = gt_fft[:len(gt_fft)//2]

# Find frequency with most power
max_freq_idx = np.argmax(positive_fft[1:]) + 1  # Skip DC
max_freq = positive_freqs[max_freq_idx]
print(f"Ground truth dominant frequency: {max_freq:.1f} Hz")

# What percentage of power is above pixel Nyquist?
power_above_nyquist = np.sum(positive_fft[positive_freqs > pixel_sample_rate/2]**2)
total_power = np.sum(positive_fft**2)
print(f"Power above pixel Nyquist ({pixel_sample_rate/2:.1f} Hz): {power_above_nyquist/total_power*100:.1f}%")
