#!/usr/bin/env python3
"""
NEW APPROACH: Use the vertical distribution shape to detect rapid transitions

When a spike occurs within a pixel column, the trace pixels are spread vertically.
The TOP and BOTTOM of this distribution tell us the extremes of the spike!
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
from signal_extractor import find_baseline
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


def extract_with_vertical_analysis(lead_image: np.ndarray, baseline_y: float, threshold: int = 40) -> tuple:
    """
    For each column, analyze the vertical distribution of trace pixels
    If there's significant spread, extract TOP and BOTTOM to capture rapid transitions
    """
    height, width = lead_image.shape[:2]

    x_positions = []
    y_values = []

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]

        # Try MULTIPLE thresholds to catch transitions
        thresholds_to_try = [threshold, threshold + 20, threshold + 40]
        all_black_positions = []

        for t in thresholds_to_try:
            black_mask = (r < t) & (g < t) & (b < t)
            if np.any(black_mask):
                all_black_positions.extend(np.where(black_mask)[0].tolist())

        if len(all_black_positions) == 0:
            continue

        all_black_positions = np.array(sorted(set(all_black_positions)))

        # Filter text
        if len(all_black_positions) > 25:
            continue

        # Analyze vertical distribution
        y_min = np.min(all_black_positions)
        y_max = np.max(all_black_positions)
        spread = y_max - y_min

        if spread > 5:
            # Significant vertical spread - extract BOTH extremes
            # This captures the rapid transition

            # Sample at beginning of transition (top/min Y = most positive)
            x_positions.append(col - 0.3)
            y_values.append(baseline_y - y_min)

            # Sample at middle
            y_mid = np.median(all_black_positions)
            x_positions.append(col)
            y_values.append(baseline_y - y_mid)

            # Sample at end of transition (bottom/max Y = most negative)
            x_positions.append(col + 0.3)
            y_values.append(baseline_y - y_max)
        else:
            # Normal thin trace
            y_mid = np.median(all_black_positions)
            x_positions.append(col)
            y_values.append(baseline_y - y_mid)

    return np.array(x_positions), np.array(y_values)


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

print("=" * 70)
print("EXTRACTING WITH VERTICAL DISTRIBUTION ANALYSIS")
print("=" * 70)
print()

# Try different threshold values
for threshold in [30, 40, 50, 60]:
    print(f"\nTesting threshold = {threshold}")

    x_pos, y_vals = extract_with_vertical_analysis(lead_image, baseline_y, threshold=threshold)

    print(f"  Extracted {len(x_pos)} samples from {lead_image.shape[1]} columns")
    print(f"  Extra samples: {len(x_pos) - lead_image.shape[1]}")

    # Convert to mV
    px_per_mv = px_per_mm * 10
    signal_mv = y_vals / px_per_mv

    # Resample
    mm_per_pixel = 1.0 / px_per_mm
    mm_total = lead_image.shape[1] * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    # Normalize x and interpolate
    x_normalized = x_pos / lead_image.shape[1]
    x_target = np.linspace(0, 1, samples_from_image)

    # Use linear interpolation to avoid smoothing
    interp_func = interpolate.interp1d(x_normalized, signal_mv, kind='linear',
                                       bounds_error=False, fill_value='extrapolate')
    signal_resampled = interp_func(x_target)

    # Pad
    target_samples = 2562
    if len(signal_resampled) < target_samples:
        pad_length = target_samples - len(signal_resampled)
        signal_padded = np.pad(signal_resampled, (0, pad_length), mode='edge')
    else:
        signal_padded = signal_resampled[:target_samples]

    # Load GT
    df = pd.read_csv('data/train/1457768453/1457768453.csv')
    gt_signal = df['I'].dropna().values[:target_samples]

    # Metrics
    correlation = np.corrcoef(signal_padded, gt_signal)[0, 1]
    rmse = np.sqrt(np.mean((signal_padded - gt_signal) ** 2))
    snr = compute_snr(gt_signal, signal_padded, sampling_frequency=1025)
    snr_db = 10 * np.log10(snr) if snr > 0 else -384

    print(f"  Correlation: {correlation:.6f}")
    print(f"  SNR: {snr_db:.2f} dB")

print()
print("=" * 70)
print("Baseline (threshold=40, median only): 13.60 dB")
