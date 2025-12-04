#!/usr/bin/env python3
"""
Test -0003 image with adaptive threshold detection
Find the optimal threshold for gray/blue traces
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.optimize
from scipy import interpolate
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline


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


def extract_signal_with_threshold(lead_image, baseline_y, threshold, text_filter=20):
    """Extract with configurable RGB threshold"""
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]

        # Use threshold for detection
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]

            # Apply text filter
            if len(positions) > text_filter:
                signal_trace[col] = np.nan
                continue

            signal_y = np.median(positions)
            signal_trace[col] = baseline_y - signal_y
        else:
            signal_trace[col] = np.nan

    # Interpolate NaN
    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )

    return signal_trace


# Load -0003 image
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

px_per_mm = img.shape[1] / 280.0  # Estimate from image width
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_image = leads[0]['image']

baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

# Load GT
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("TESTING ADAPTIVE THRESHOLD ON -0003 IMAGE")
print("=" * 70)
print()

results = []

# Test different thresholds
thresholds = [40, 60, 80, 100, 120, 140, 160]

for thresh in thresholds:
    print(f"Testing threshold < {thresh}...")

    signal_pixels = extract_signal_with_threshold(lead_image, baseline_y, threshold=thresh, text_filter=20)

    # Check how many non-zero pixels we got
    non_zero = np.sum(np.abs(signal_pixels) > 0.01)

    if non_zero < 100:
        print(f"  Only {non_zero} columns with signal - skipping")
        continue

    # Convert to mV and resample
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

    # Metrics
    corr = np.corrcoef(signal_padded, gt_signal)[0, 1]
    rmse = np.sqrt(np.mean((signal_padded - gt_signal) ** 2))
    snr = compute_snr(gt_signal, signal_padded, 1025)
    snr_db = 10 * np.log10(snr) if snr > 0 else -384

    results.append({
        'threshold': thresh,
        'snr_db': snr_db,
        'corr': corr,
        'rmse': rmse,
        'columns': non_zero
    })

    print(f"  SNR: {snr_db:.2f} dB, Corr: {corr:.4f}, Columns: {non_zero}/{len(signal_pixels)}")

print()
print("=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
print(f"{'Threshold':<12} {'SNR (dB)':<12} {'Correlation':<12} {'Columns'}")
print("-" * 60)
for r in results:
    print(f"< {r['threshold']:<10} {r['snr_db']:<12.2f} {r['corr']:<12.4f} {r['columns']}")

if len(results) > 0:
    best = max(results, key=lambda x: x['snr_db'])
    print()
    print(f"Best threshold: < {best['threshold']} → SNR={best['snr_db']:.2f} dB")
    print(f"Baseline (-0001 image, threshold < 40): 13.60 dB")

    if best['snr_db'] > 13.60:
        print(f"✓ -0003 IS BETTER by +{best['snr_db'] - 13.60:.2f} dB!")
    else:
        print(f"✗ -0001 is still better by +{13.60 - best['snr_db']:.2f} dB")
