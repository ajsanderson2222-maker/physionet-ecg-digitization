#!/usr/bin/env python3
"""
Smarter approach: Detect actual rapid directional changes (peaks/valleys)
by looking at the trace trajectory across consecutive columns
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import scipy.signal
import scipy.optimize
from scipy import interpolate
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline
from calibration_pulse_detector import extract_baseline_from_pulse


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    label_mean, pred_mean = np.mean(label_arr), np.mean(pred_arr)
    label_arr_centered = label_arr - label_mean
    pred_arr_centered = pred_arr - pred_mean
    correlation = scipy.signal.correlate(label_arr_centered, pred_arr_centered, mode='full')
    n_label, n_pred = np.size(label_arr), np.size(pred_arr)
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
    aligned_pred = np.concatenate((np.full(start_padding_len, np.nan), pred_arr[pred_slice_start:pred_slice_end], np.full(end_padding_len, np.nan)))
    def objective_func(v_shift):
        return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)
    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
        aligned_pred -= results.x
    return aligned_pred


def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int = 1025) -> float:
    MAX_TIME_SHIFT, PERFECT_SCORE = 0.2, 1e6
    max_shift_samples = int(sampling_frequency * MAX_TIME_SHIFT)
    aligned_pred = align_signals(label, prediction, max_shift_samples)
    prediction = aligned_pred.copy()
    prediction[~np.isfinite(prediction)] = 0
    noise = label - prediction
    p_signal, p_noise = np.sum(label**2), np.sum(noise**2)
    if p_noise == 0:
        return PERFECT_SCORE
    return min((p_signal / p_noise), PERFECT_SCORE) if p_signal > 0 else 0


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

# Extract basic signal first
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

print("=" * 70)
print("DETECTING LOCAL PEAKS/VALLEYS FOR EXTRA SAMPLING")
print("=" * 70)
print()

# Find local peaks and valleys in the raw pixel signal
# These represent rapid directional changes we want to capture better

# Use scipy's peak detection
peaks, _ = scipy.signal.find_peaks(signal_mv_raw, prominence=0.02)  # 0.02mV prominence
valleys, _ = scipy.signal.find_peaks(-signal_mv_raw, prominence=0.02)

print(f"Detected {len(peaks)} peaks")
print(f"Detected {len(valleys)} valleys")
print(f"Total critical points: {len(peaks) + len(valleys)}")
print()

# Build enhanced signal with extra samples at peaks/valleys
x_positions = []
y_values = []

# Mark which indices are peaks/valleys
critical_points = set(peaks) | set(valleys)

for i in range(len(signal_mv_raw)):
    if i in critical_points:
        # This is a peak or valley - add it with emphasis
        # Add samples slightly before and after to better capture the extremum
        if i > 0:
            x_positions.append(i - 0.3)
            y_values.append(signal_mv_raw[i-1])

        x_positions.append(i)
        y_values.append(signal_mv_raw[i])

        if i < len(signal_mv_raw) - 1:
            x_positions.append(i + 0.3)
            y_values.append(signal_mv_raw[i+1])
    else:
        # Normal point
        x_positions.append(i)
        y_values.append(signal_mv_raw[i])

x_positions = np.array(x_positions)
y_values = np.array(y_values)

print(f"Enhanced from {len(signal_mv_raw)} to {len(y_values)} samples")
print(f"Extra samples: {len(y_values) - len(signal_mv_raw)}")
print()

# Resample to target
mm_per_pixel = 1.0 / px_per_mm
mm_total = len(signal_mv_raw) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * 1025)

# Normalize x
x_normalized = x_positions / len(signal_mv_raw)
x_target = np.linspace(0, 1, samples_from_image)

interp_func = interpolate.interp1d(x_normalized, y_values, kind='cubic',
                                   bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_target)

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

# Calculate metrics
correlation = np.corrcoef(signal_padded, gt_signal)[0, 1]
rmse = np.sqrt(np.mean((signal_padded - gt_signal) ** 2))
snr = compute_snr(gt_signal, signal_padded, sampling_frequency=1025)
snr_db = 10 * np.log10(snr) if snr > 0 else -384

print("=" * 70)
print("RESULTS")
print("=" * 70)
print(f"Correlation: {correlation:.6f}")
print(f"RMSE:        {rmse:.6f} mV")
print(f"SNR:         {snr:.4f} ({snr_db:.2f} dB)")
print()
print("Compare to baseline: 13.60 dB")
print(f"Improvement: {snr_db - 13.60:.2f} dB")
