#!/usr/bin/env python3
"""
Test different smoothing configurations to optimize SNR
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
    """Align prediction to label using time and vertical shift"""
    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)

    label_mean = np.mean(label_arr)
    pred_mean = np.mean(pred_arr)

    label_arr_centered = label_arr - label_mean
    pred_arr_centered = pred_arr - pred_mean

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

    def objective_func(v_shift):
        return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)

    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
        vertical_shift = results.x
        aligned_pred -= vertical_shift

    return aligned_pred


def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int = 1025) -> float:
    """Compute SNR between label and prediction"""
    MAX_TIME_SHIFT = 0.2
    PERFECT_SCORE = 1e6

    max_shift_samples = int(sampling_frequency * MAX_TIME_SHIFT)
    aligned_pred = align_signals(label, prediction, max_shift_samples)

    prediction = aligned_pred.copy()
    prediction[~np.isfinite(prediction)] = 0

    noise = label - prediction
    p_signal = np.sum(label**2)
    p_noise = np.sum(noise**2)

    if p_noise == 0:
        snr = PERFECT_SCORE
    elif p_signal == 0:
        snr = 0
    else:
        snr = min((p_signal / p_noise), PERFECT_SCORE)

    return snr


def resample_signal_method(signal: np.ndarray, target_length: int, method: str = 'cubic') -> np.ndarray:
    """Resample signal with different interpolation methods"""
    if len(signal) == target_length:
        return signal

    x_old = np.linspace(0, 1, len(signal))
    x_new = np.linspace(0, 1, target_length)

    if method == 'linear':
        interp_func = interpolate.interp1d(x_old, signal, kind='linear',
                                           bounds_error=False, fill_value='extrapolate')
    elif method == 'cubic':
        interp_func = interpolate.interp1d(x_old, signal, kind='cubic',
                                           bounds_error=False, fill_value='extrapolate')
    else:
        raise ValueError(f"Unknown method: {method}")

    return interp_func(x_new)


def smooth_signal(signal: np.ndarray, method: str = 'none') -> np.ndarray:
    """Apply different smoothing methods"""
    if method == 'none':
        return signal
    elif method == 'savgol3':
        if len(signal) > 3:
            return scipy.signal.savgol_filter(signal, 3, polyorder=2)
        return signal
    elif method == 'savgol5':
        if len(signal) > 5:
            return scipy.signal.savgol_filter(signal, 5, polyorder=2)
        return signal
    elif method == 'savgol7':
        if len(signal) > 7:
            return scipy.signal.savgol_filter(signal, 7, polyorder=2)
        return signal
    else:
        raise ValueError(f"Unknown method: {method}")


# Load data
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Extract Lead I
px_per_mm = 7.895
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]
lead_image = lead_i['image']

# Get baseline
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

# Extract raw signal
signal_pixels = extract_signal_column_min(lead_image, baseline_y)

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("TESTING SMOOTHING AND RESAMPLING OPTIONS")
print("=" * 70)
print()

# Test different combinations
configs = [
    {'smooth': 'none', 'resample': 'linear', 'desc': 'No smoothing + Linear interpolation'},
    {'smooth': 'none', 'resample': 'cubic', 'desc': 'No smoothing + Cubic interpolation'},
    {'smooth': 'savgol3', 'resample': 'linear', 'desc': 'Savgol-3 + Linear interpolation'},
    {'smooth': 'savgol3', 'resample': 'cubic', 'desc': 'Savgol-3 + Cubic interpolation (current)'},
    {'smooth': 'savgol5', 'resample': 'linear', 'desc': 'Savgol-5 + Linear interpolation'},
    {'smooth': 'savgol7', 'resample': 'linear', 'desc': 'Savgol-7 + Linear interpolation'},
]

results = []

for config in configs:
    # Apply smoothing
    signal_smoothed = smooth_signal(signal_pixels, method=config['smooth'])

    # Convert to mV
    px_per_mv = px_per_mm * 10
    signal_mv = signal_smoothed / px_per_mv

    # Resample
    mm_per_pixel = 1.0 / px_per_mm
    mm_total = len(signal_mv) * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    signal_mv_resampled = resample_signal_method(signal_mv, samples_from_image, method=config['resample'])

    # Pad
    if len(signal_mv_resampled) < target_samples:
        pad_length = target_samples - len(signal_mv_resampled)
        signal_mv_padded = np.pad(signal_mv_resampled, (0, pad_length), mode='edge')
    else:
        signal_mv_padded = signal_mv_resampled[:target_samples]

    # Calculate metrics
    correlation = np.corrcoef(signal_mv_padded, gt_signal)[0, 1]
    rmse = np.sqrt(np.mean((signal_mv_padded - gt_signal) ** 2))
    snr = compute_snr(gt_signal, signal_mv_padded, sampling_frequency=1025)
    snr_db = 10 * np.log10(snr) if snr > 0 else -384

    results.append({
        'config': config['desc'],
        'corr': correlation,
        'rmse': rmse,
        'snr': snr,
        'snr_db': snr_db
    })

    print(f"{config['desc']:50s}")
    print(f"  Correlation: {correlation:.6f}")
    print(f"  RMSE:        {rmse:.6f} mV")
    print(f"  SNR:         {snr:.4f} ({snr_db:.2f} dB)")
    print()

# Find best
print("=" * 70)
print("BEST CONFIGURATIONS")
print("=" * 70)

best_snr_idx = max(range(len(results)), key=lambda i: results[i]['snr_db'])
best_corr_idx = max(range(len(results)), key=lambda i: results[i]['corr'])
best_rmse_idx = min(range(len(results)), key=lambda i: results[i]['rmse'])

print(f"\nBest SNR: {results[best_snr_idx]['config']}")
print(f"  SNR: {results[best_snr_idx]['snr_db']:.2f} dB")

print(f"\nBest Correlation: {results[best_corr_idx]['config']}")
print(f"  Corr: {results[best_corr_idx]['corr']:.6f}")

print(f"\nBest RMSE: {results[best_rmse_idx]['config']}")
print(f"  RMSE: {results[best_rmse_idx]['rmse']:.6f} mV")
