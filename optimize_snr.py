#!/usr/bin/env python3
"""
Comprehensive optimization of trace extraction for best SNR
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import scipy.signal
import scipy.optimize
from scipy import interpolate
from itertools import product
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import find_baseline
from calibration_pulse_detector import extract_baseline_from_pulse


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    """Align prediction to label"""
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
    """Compute SNR"""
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


def extract_trace_custom(lead_image: np.ndarray, baseline_y: float,
                         threshold: int = 60,
                         aggregation: str = 'weighted',
                         text_filter_size: int = 20) -> np.ndarray:
    """Extract trace with custom parameters"""
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b = column_bgr[:, 0]
        g = column_bgr[:, 1]
        r = column_bgr[:, 2]

        # Apply threshold
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]

            # Filter text labels
            if len(black_positions) > text_filter_size:
                signal_trace[col] = np.nan
                continue

            # Different aggregation methods
            if aggregation == 'min':
                # Topmost pixel (highest on screen = smallest Y = most positive deflection)
                signal_y = np.min(black_positions)
            elif aggregation == 'max':
                # Bottommost pixel
                signal_y = np.max(black_positions)
            elif aggregation == 'median':
                # Middle pixel
                signal_y = np.median(black_positions)
            elif aggregation == 'mean':
                # Mean position
                signal_y = np.mean(black_positions)
            elif aggregation == 'weighted':
                # Weighted by darkness (current method)
                if len(black_positions) <= 5:
                    signal_y = np.median(black_positions)
                else:
                    brightness = (r[black_mask] + g[black_mask] + b[black_mask]) / 3.0
                    weights = 255 - brightness
                    signal_y = np.average(black_positions, weights=weights)
            else:
                signal_y = np.median(black_positions)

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
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]
lead_image = lead_i['image']

baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 80)
print("COMPREHENSIVE SNR OPTIMIZATION")
print("=" * 80)
print()

# Test parameters
thresholds = [40, 50, 60, 70, 80]
aggregations = ['min', 'median', 'mean', 'max', 'weighted']
text_filters = [15, 20, 25]
resample_methods = ['linear', 'cubic']

results = []
best_snr = -np.inf
best_config = None

total_tests = len(thresholds) * len(aggregations) * len(text_filters) * len(resample_methods)
test_count = 0

print(f"Testing {total_tests} configurations...\n")

for threshold, aggregation, text_filter, resample_method in product(thresholds, aggregations, text_filters, resample_methods):
    test_count += 1

    # Extract trace
    signal_pixels = extract_trace_custom(lead_image, baseline_y,
                                         threshold=threshold,
                                         aggregation=aggregation,
                                         text_filter_size=text_filter)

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

    if resample_method == 'linear':
        interp_func = interpolate.interp1d(x_old, signal_mv, kind='linear',
                                           bounds_error=False, fill_value='extrapolate')
    else:
        interp_func = interpolate.interp1d(x_old, signal_mv, kind='cubic',
                                           bounds_error=False, fill_value='extrapolate')

    signal_mv_resampled = interp_func(x_new)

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

    config = {
        'threshold': threshold,
        'aggregation': aggregation,
        'text_filter': text_filter,
        'resample': resample_method,
        'corr': correlation,
        'rmse': rmse,
        'snr': snr,
        'snr_db': snr_db
    }
    results.append(config)

    if snr_db > best_snr:
        best_snr = snr_db
        best_config = config
        print(f"[{test_count}/{total_tests}] NEW BEST: thresh={threshold}, agg={aggregation:8s}, text={text_filter}, resample={resample_method:6s} → SNR={snr_db:.2f} dB")

# Sort results by SNR
results.sort(key=lambda x: x['snr_db'], reverse=True)

print()
print("=" * 80)
print("TOP 10 CONFIGURATIONS")
print("=" * 80)
print(f"{'Rank':<6} {'Thresh':<8} {'Agg':<10} {'Text':<6} {'Resample':<8} {'SNR (dB)':<10} {'Corr':<8} {'RMSE':<8}")
print("-" * 80)

for i, config in enumerate(results[:10]):
    print(f"{i+1:<6} {config['threshold']:<8} {config['aggregation']:<10} {config['text_filter']:<6} "
          f"{config['resample']:<8} {config['snr_db']:<10.2f} {config['corr']:<8.5f} {config['rmse']:<8.5f}")

print()
print("=" * 80)
print("BEST CONFIGURATION")
print("=" * 80)
print(f"  Threshold:       {best_config['threshold']}")
print(f"  Aggregation:     {best_config['aggregation']}")
print(f"  Text filter:     {best_config['text_filter']}")
print(f"  Resample method: {best_config['resample']}")
print(f"  SNR:             {best_config['snr_db']:.2f} dB")
print(f"  Correlation:     {best_config['corr']:.6f}")
print(f"  RMSE:            {best_config['rmse']:.6f} mV")
print("=" * 80)
