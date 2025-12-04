#!/usr/bin/env python3
"""
Explore better methods for extracting line shapes from pixel data
Instead of just median, use:
1. Edge detection / Hough transform
2. Skeleton extraction
3. Contour tracing
4. Min/max tracking for vertical segments
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.optimize
from scipy import interpolate, ndimage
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


def extract_skeleton(lead_image: np.ndarray, baseline_y: float) -> np.ndarray:
    """Extract using morphological skeleton"""
    # Create binary mask of trace
    b, g, r = lead_image[:,:,0], lead_image[:,:,1], lead_image[:,:,2]
    trace_mask = (r < 40) & (g < 40) & (b < 40)

    # Skeletonize
    from skimage.morphology import skeletonize
    skeleton = skeletonize(trace_mask)

    # Extract centerline for each column
    signal = []
    for col in range(lead_image.shape[1]):
        skel_col = skeleton[:, col]
        if np.any(skel_col):
            # Take median of skeleton pixels
            y_pos = np.median(np.where(skel_col)[0])
            signal.append(baseline_y - y_pos)
        else:
            signal.append(np.nan)

    return np.array(signal)


def extract_minmax(lead_image: np.ndarray, baseline_y: float, threshold: int = 10) -> tuple:
    """
    Extract min/max for columns with vertical segments
    Returns (x_positions, y_values) with potential duplicates for spikes
    """
    x_pos, y_vals = [], []

    for col in range(lead_image.shape[1]):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < 40) & (g < 40) & (b < 40)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]

            # Don't filter ANY columns - handle all
            y_min, y_max = np.min(positions), np.max(positions)
            spread = y_max - y_min

            if spread >= threshold:
                # Vertical segment - extract min, median, max
                x_pos.extend([col - 0.3, col, col + 0.3])
                y_vals.extend([
                    baseline_y - y_min,  # Top (most positive)
                    baseline_y - np.median(positions),  # Middle
                    baseline_y - y_max   # Bottom (most negative)
                ])
            else:
                # Normal - just median
                x_pos.append(col)
                y_vals.append(baseline_y - np.median(positions))

    return np.array(x_pos), np.array(y_vals)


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
print("TESTING DIFFERENT LINE EXTRACTION METHODS")
print("=" * 70)
print()

methods = {}

# Method 1: Current (median, filter >20)
from signal_extractor import extract_signal_column_min
signal_current = extract_signal_column_min(lead_image, baseline_y)
methods['Current (median, filter>20)'] = signal_current

# Method 2: Skeleton
signal_skeleton = extract_skeleton(lead_image, baseline_y)
methods['Skeleton extraction'] = signal_skeleton

# Method 3: Min/Max for vertical segments
x_minmax, y_minmax = extract_minmax(lead_image, baseline_y, threshold=10)
print(f"Min/Max method extracted {len(x_minmax)} samples from {lead_image.shape[1]} columns")
print(f"  Extra samples: {len(x_minmax) - lead_image.shape[1]}")

# Test each method
results = []

for name, signal_pixels in methods.items():
    # Convert to mV
    px_per_mv = px_per_mm * 10
    signal_mv = signal_pixels / px_per_mv

    # Resample
    mm_per_pixel = 1.0 / px_per_mm
    mm_total = len(signal_mv) * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    x_old = np.linspace(0, 1, len(signal_mv))
    x_new = np.linspace(0, 1, samples_from_image)
    interp_func = interpolate.interp1d(x_old, signal_mv, kind='cubic', bounds_error=False, fill_value='extrapolate')
    signal_resampled = interp_func(x_new)

    # Pad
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
        'name': name,
        'corr': corr,
        'rmse': rmse,
        'snr_db': snr_db
    })

    print(f"{name:30s}: SNR={snr_db:6.2f} dB, Corr={corr:.4f}")

# Test min/max method
print()
signal_mv_minmax = y_minmax / px_per_mv
x_normalized = x_minmax / lead_image.shape[1]
x_target = np.linspace(0, 1, samples_from_image)
interp_func = interpolate.interp1d(x_normalized, signal_mv_minmax, kind='linear', bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_target)
if len(signal_resampled) < target_samples:
    signal_padded = np.pad(signal_resampled, (0, target_samples - len(signal_resampled)), mode='edge')
else:
    signal_padded = signal_resampled[:target_samples]

corr = np.corrcoef(signal_padded, gt_signal)[0, 1]
snr = compute_snr(gt_signal, signal_padded, 1025)
snr_db = 10 * np.log10(snr)
print(f"{'Min/Max (no filter, thresh=10)':30s}: SNR={snr_db:6.2f} dB, Corr={corr:.4f}")

print()
print("=" * 70)
print(f"Baseline (current): 13.60 dB")
