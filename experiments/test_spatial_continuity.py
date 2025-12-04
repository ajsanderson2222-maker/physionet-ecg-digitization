#!/usr/bin/env python3
"""
Test spatial continuity filtering at the PIXEL level
For each detected pixel at (col, y), check if neighboring columns have pixels at similar Y
If isolated (no spatial neighbors), filter it out as noise/text
If connected, keep it as part of the trace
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


def extract_with_spatial_continuity(lead_image: np.ndarray, baseline_y: float, y_tolerance: int = 5, min_neighbors: int = 1):
    """
    Extract signal using spatial continuity filtering at pixel level

    Args:
        lead_image: Lead image
        baseline_y: Baseline Y coordinate
        y_tolerance: Maximum Y distance to consider a neighbor (pixels)
        min_neighbors: Minimum neighbors required to keep a pixel
    """
    height, width = lead_image.shape[:2]

    # First pass: collect ALL detected pixels
    pixel_map = {}  # col -> list of y positions

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < 40) & (g < 40) & (b < 40)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]
            pixel_map[col] = positions

    print(f"Detected pixels in {len(pixel_map)} columns")
    total_pixels = sum(len(positions) for positions in pixel_map.values())
    print(f"Total pixels: {total_pixels}")

    # Second pass: filter pixels based on spatial continuity
    # For each pixel, check if neighboring columns have pixels at similar Y
    filtered_pixel_map = {}
    filtered_count = 0

    for col, y_positions in pixel_map.items():
        valid_y = []

        for y_pos in y_positions:
            # Check left and right neighbors
            neighbor_count = 0

            # Check left neighbor (col - 1)
            if col - 1 in pixel_map:
                left_y = pixel_map[col - 1]
                # Check if any pixel in left column is within y_tolerance
                if np.any(np.abs(left_y - y_pos) <= y_tolerance):
                    neighbor_count += 1

            # Check right neighbor (col + 1)
            if col + 1 in pixel_map:
                right_y = pixel_map[col + 1]
                # Check if any pixel in right column is within y_tolerance
                if np.any(np.abs(right_y - y_pos) <= y_tolerance):
                    neighbor_count += 1

            # Keep pixel if it has enough neighbors
            if neighbor_count >= min_neighbors:
                valid_y.append(y_pos)
            else:
                filtered_count += 1

        if len(valid_y) > 0:
            filtered_pixel_map[col] = np.array(valid_y)

    print(f"Filtered out {filtered_count} isolated pixels ({100*filtered_count/total_pixels:.1f}%)")
    print(f"Kept {total_pixels - filtered_count} pixels")

    # Third pass: extract signal from filtered pixels
    signal_trace = np.zeros(width)

    for col in range(width):
        if col in filtered_pixel_map:
            positions = filtered_pixel_map[col]
            signal_y = np.median(positions)
            signal_trace[col] = baseline_y - signal_y
        else:
            signal_trace[col] = np.nan

    # Interpolate NaN values
    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )
    else:
        signal_trace[np.isnan(signal_trace)] = 0.0

    return signal_trace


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
print("TESTING SPATIAL CONTINUITY FILTERING")
print("=" * 70)
print()

# Test different y_tolerance values
results = []

for y_tol in [3, 5, 7, 10, 15]:
    print(f"\n--- Testing y_tolerance = {y_tol} pixels, min_neighbors = 1 ---")

    signal_pixels = extract_with_spatial_continuity(lead_image, baseline_y, y_tolerance=y_tol, min_neighbors=1)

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
        'y_tol': y_tol,
        'snr_db': snr_db,
        'corr': corr,
        'rmse': rmse
    })

    print(f"  SNR: {snr_db:.2f} dB, Corr: {corr:.4f}, RMSE: {rmse:.4f} mV")

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"{'y_tolerance':<15} {'SNR (dB)':<12} {'Correlation':<12} {'RMSE (mV)'}")
print("-" * 55)
for r in results:
    print(f"{r['y_tol']:<15} {r['snr_db']:<12.2f} {r['corr']:<12.4f} {r['rmse']:.4f}")

print()
print(f"Baseline (current >20 pixel filter): 13.60 dB")

# Find best
best = max(results, key=lambda x: x['snr_db'])
print(f"\nBest: y_tolerance={best['y_tol']} → SNR={best['snr_db']:.2f} dB")
if best['snr_db'] > 13.60:
    print(f"✓ IMPROVEMENT: +{best['snr_db'] - 13.60:.2f} dB")
