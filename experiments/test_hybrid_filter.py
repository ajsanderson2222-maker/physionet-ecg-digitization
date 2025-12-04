#!/usr/bin/env python3
"""
Hybrid approach:
1. Filter out columns with >20 pixels (text labels)
2. For remaining pixels, apply spatial continuity check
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
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline, extract_signal_column_min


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
leads = split_row_into_leads(rows[0], img, px_per_mm=px_per_mm)
lead_image = leads[0]['image']
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

# Load GT
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("ANALYZING CURRENT METHOD")
print("=" * 70)
print()

# Check what the current method is actually doing
height, width = lead_image.shape[:2]

# Collect statistics
columns_with_pixels = []
columns_filtered = []
column_stats = []

for col in range(width):
    column_bgr = lead_image[:, col, :]
    b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        positions = np.where(black_mask)[0]
        num_pixels = len(positions)
        spread = np.max(positions) - np.min(positions)

        column_stats.append({
            'col': col,
            'num_pixels': num_pixels,
            'spread': spread,
            'filtered': num_pixels > 20
        })

        if num_pixels > 20:
            columns_filtered.append(col)
        else:
            columns_with_pixels.append(col)

print(f"Total columns with detected pixels: {len(column_stats)}")
print(f"Columns kept (≤20 pixels): {len(columns_with_pixels)}")
print(f"Columns filtered (>20 pixels): {len(columns_filtered)}")
print()

# Show filtered columns
if len(columns_filtered) > 0:
    print("Filtered columns:")
    for stat in column_stats:
        if stat['filtered']:
            print(f"  Col {stat['col']:3d}: {stat['num_pixels']:2d} pixels, spread={stat['spread']:2d}px")
print()

# Current method baseline
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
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

corr = np.corrcoef(signal_padded, gt_signal)[0, 1]
snr = compute_snr(gt_signal, signal_padded, 1025)
snr_db = 10 * np.log10(snr)

print(f"Current method (>20 pixel filter, median): SNR={snr_db:.2f} dB, Corr={corr:.4f}")
print()

# Check if those filtered columns are actually problematic
# What if we DON'T filter any columns?
print("=" * 70)
print("TESTING: NO FILTERING AT ALL")
print("=" * 70)
print()

signal_trace_no_filter = np.zeros(width)
for col in range(width):
    column_bgr = lead_image[:, col, :]
    b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        positions = np.where(black_mask)[0]
        signal_y = np.median(positions)
        signal_trace_no_filter[col] = baseline_y - signal_y
    else:
        signal_trace_no_filter[col] = np.nan

# Interpolate NaN
valid_mask = ~np.isnan(signal_trace_no_filter)
if np.sum(valid_mask) > 2:
    valid_indices = np.where(valid_mask)[0]
    signal_trace_no_filter[~valid_mask] = np.interp(
        np.where(~valid_mask)[0],
        valid_indices,
        signal_trace_no_filter[valid_mask]
    )

signal_mv_no_filter = signal_trace_no_filter / px_per_mv
x_old = np.linspace(0, 1, len(signal_mv_no_filter))
x_new = np.linspace(0, 1, samples_from_image)
interp_func = interpolate.interp1d(x_old, signal_mv_no_filter, kind='cubic', bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_new)
if len(signal_resampled) < target_samples:
    signal_padded_no_filter = np.pad(signal_resampled, (0, target_samples - len(signal_resampled)), mode='edge')
else:
    signal_padded_no_filter = signal_resampled[:target_samples]

corr_no_filter = np.corrcoef(signal_padded_no_filter, gt_signal)[0, 1]
snr_no_filter = compute_snr(gt_signal, signal_padded_no_filter, 1025)
snr_db_no_filter = 10 * np.log10(snr_no_filter)

print(f"No filtering (use all columns, median): SNR={snr_db_no_filter:.2f} dB, Corr={corr_no_filter:.4f}")
print()

if snr_db_no_filter > snr_db:
    print(f"✓ NO FILTER IS BETTER by +{snr_db_no_filter - snr_db:.2f} dB!")
    print("The >20 pixel filter may be removing important spike data!")
else:
    print(f"✗ Current filter is better by +{snr_db - snr_db_no_filter:.2f} dB")
    print("The >20 pixel filter is correctly removing text/noise")
