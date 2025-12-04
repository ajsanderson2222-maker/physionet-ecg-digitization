#!/usr/bin/env python3
"""
Compare extracted signal vs ground truth with overlay
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.optimize
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline, smooth_and_clean_signal, resample_signal
from calibration_pulse_detector import extract_baseline_from_pulse


# Competition SNR metric functions
def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    """Align prediction to label using time and vertical shift (from competition metric)"""
    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)

    label_mean = np.mean(label_arr)
    pred_mean = np.mean(pred_arr)

    label_arr_centered = label_arr - label_mean
    pred_arr_centered = pred_arr - pred_mean

    # Compute correlation and find optimal time shift
    correlation = scipy.signal.correlate(label_arr_centered, pred_arr_centered, mode='full')

    n_label = np.size(label_arr)
    n_pred = np.size(pred_arr)

    lags = scipy.signal.correlation_lags(n_label, n_pred, mode='full')
    valid_lags_mask = (lags >= -max_shift) & (lags <= max_shift)

    max_correlation = np.nanmax(correlation[valid_lags_mask])
    all_max_indices = np.flatnonzero(correlation == max_correlation)
    best_idx = min(all_max_indices, key=lambda i: abs(lags[i]))
    time_shift = lags[best_idx]

    start_padding_len = max(time_shift, 0)
    pred_slice_start = max(-time_shift, 0)
    pred_slice_end = min(n_label - time_shift, n_pred)
    end_padding_len = max(n_label - n_pred - time_shift, 0)
    aligned_pred = np.concatenate((
        np.full(start_padding_len, np.nan),
        pred_arr[pred_slice_start:pred_slice_end],
        np.full(end_padding_len, np.nan)
    ))

    # Optimize vertical shift
    def objective_func(v_shift):
        return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)

    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
        vertical_shift = results.x
        aligned_pred -= vertical_shift

    return aligned_pred


def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int = 1025) -> float:
    """Compute SNR between label and prediction (from competition metric)"""
    MAX_TIME_SHIFT = 0.2  # seconds
    PERFECT_SCORE = 1e6

    # Align signals
    max_shift_samples = int(sampling_frequency * MAX_TIME_SHIFT)
    aligned_pred = align_signals(label, prediction, max_shift_samples)

    # Compute power
    prediction = aligned_pred.copy()
    prediction[~np.isfinite(prediction)] = 0

    noise = label - prediction
    p_signal = np.sum(label**2)
    p_noise = np.sum(noise**2)

    # Compute SNR
    if p_noise == 0:
        snr = PERFECT_SCORE
    elif p_signal == 0:
        snr = 0
    else:
        snr = min((p_signal / p_noise), PERFECT_SCORE)

    return snr

# Load and process image
img = cv2.imread('data/train/1457768453/1457768453-0006.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Extract Lead I from row 0
row_0 = rows[0]
# Use OPTIMIZED calibration: determined by correlation optimization
px_per_mm = 7.895  # Optimal value from calibration sweep
print(f"Using optimized calibration: {px_per_mm:.6f} px/mm")
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]  # Lead I

lead_image = lead_i['image']
print(f"Lead I image: {lead_image.shape}")

# Get baseline
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

print(f"Baseline Y: {baseline_y:.1f}")

# Extract signal (in pixels) - EXACT same method as lead_splitting
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
print(f"Extracted signal: {len(signal_pixels)} pixels")
print(f"Signal pixel range: [{signal_pixels.min():.1f}, {signal_pixels.max():.1f}] pixels")

# DO NOT skip calibration pulse - the lead boundaries are already shifted!
# We were double-removing by shifting boundaries AND cropping signal
signal_pixels_to_use = signal_pixels
print(f"Using full signal (boundaries already account for cal pulse): {len(signal_pixels_to_use)} pixels")

# Convert to millivolts using simple direct conversion
# Standard ECG: 10mm = 1mV vertically
# At 8 px/mm: 80 pixels = 1mV
# Therefore: 1 pixel = 1/80 mV = 0.0125 mV
px_per_mv = px_per_mm * 10  # 80 pixels per mV
signal_mv_pixels = signal_pixels_to_use / px_per_mv

print(f"Signal mV range: [{signal_mv_pixels.min():.3f}, {signal_mv_pixels.max():.3f}] mV")
print(f"Signal length: {len(signal_mv_pixels)} pixels")

# Convert pixels to time samples at 1025 Hz
# Each pixel = 1/8 mm = 0.125 mm
# At 25 mm/s: 0.125 mm = 0.005 seconds per pixel
# 480 pixels = 60 mm = 2.4 seconds = 2460 samples at 1025 Hz
mm_per_pixel = 1.0 / px_per_mm  # 0.125 mm
mm_total = len(signal_mv_pixels) * mm_per_pixel  # 60 mm
seconds_total = mm_total / 25.0  # 2.4 seconds
samples_from_image = int(seconds_total * 1025)  # 2460 samples

print(f"Time represented: {mm_total:.1f} mm = {seconds_total:.3f} seconds = {samples_from_image} samples")

# Resample from 480 pixels to 2460 samples (this preserves waveform shape)
signal_mv_resampled = resample_signal(signal_mv_pixels, samples_from_image)
print(f"Resampled from {len(signal_mv_pixels)} pixels to {len(signal_mv_resampled)} samples")

# Now pad to reach 2562 samples (only ~100 samples of padding)
target_samples = 2562
pad_length = 0
if len(signal_mv_resampled) < target_samples:
    # Pad with last value
    pad_length = target_samples - len(signal_mv_resampled)
    signal_mv_padded = np.pad(signal_mv_resampled, (0, pad_length), mode='edge')
    pad_time = pad_length / 1025
    print(f"Padded with {pad_length} samples (last {pad_time:.3f} seconds)")
else:
    signal_mv_padded = signal_mv_resampled[:target_samples]
    print(f"Truncated to {target_samples} samples")

print(f"Final length: {len(signal_mv_padded)} samples")

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:target_samples]
print(f"Ground truth: {len(gt_signal)} samples")
print(f"GT range: [{gt_signal.min():.3f}, {gt_signal.max():.3f}] mV")

# Calculate metrics
correlation = np.corrcoef(signal_mv_padded, gt_signal)[0, 1]
rmse = np.sqrt(np.mean((signal_mv_padded - gt_signal) ** 2))

# Calculate SNR (competition metric)
snr = compute_snr(gt_signal, signal_mv_padded, sampling_frequency=1025)
snr_db = 10 * np.log10(snr) if snr > 0 else -384

print(f"\nMetrics:")
print(f"  Correlation: {correlation:.3f}")
print(f"  RMSE: {rmse:.4f} mV")
print(f"  SNR: {snr:.2f} ({snr_db:.2f} dB)")

# Create visualization
fig, axes = plt.subplots(4, 1, figsize=(16, 12))
time = np.arange(len(gt_signal)) / 1025  # Time in seconds

# 1. Lead image with baseline
ax = axes[0]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax.set_title(f'Lead I Image ({lead_image.shape[1]}px wide) - Boundaries already shifted to skip cal pulse',
             fontweight='bold', fontsize=14)
ax.legend()
ax.set_xlabel('X (pixels)')

# 2. Extracted signal (first 0.5s)
ax = axes[1]
samples_500ms = int(0.5 * 1025)
ax.plot(time[:samples_500ms], signal_mv_padded[:samples_500ms], 'b-', linewidth=1.5, label='Extracted')
ax.set_title('Extracted Signal (first 0.5s)', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()

# 3. Ground truth (first 0.5s)
ax = axes[2]
ax.plot(time[:samples_500ms], gt_signal[:samples_500ms], 'r-', linewidth=1.5, label='Ground Truth')
ax.set_title('Ground Truth Signal (first 0.5s)', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()

# 4. Overlay comparison (full signal)
ax = axes[3]
ax.plot(time, signal_mv_padded, 'b-', linewidth=1, alpha=0.7, label='Extracted (padded at end)')
ax.plot(time, gt_signal, 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
# Mark where padding starts
pad_start_time = samples_from_image / 1025
if pad_length > 0:
    ax.axvline(pad_start_time, color='yellow', linestyle=':', linewidth=2, label=f'Padding starts ({pad_start_time:.2f}s)')
ax.set_title(f'Full Signal Overlay | Corr={correlation:.3f}, RMSE={rmse:.4f} mV, SNR={snr_db:.2f} dB',
             fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 2.5)

plt.tight_layout()
plt.savefig('outputs/extracted_vs_ground_truth.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/extracted_vs_ground_truth.png")
