#!/usr/bin/env python3
"""
Directional extraction: use min for upward movement, max for downward, median for flat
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
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline


def align_signals(label, pred, max_shift=float('inf')):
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


def compute_snr(label, prediction, sampling_frequency=1025):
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


def extract_signal_directional(lead_image, baseline_y, threshold, text_filter=20, lookback=3):
    """
    Directional extraction based on slope:
    - Upward movement: use MIN (capture peaks)
    - Downward movement: use MAX (capture valleys)
    - Flat: use MEDIAN

    Args:
        lookback: Number of previous columns to use for slope estimation
    """
    height, width = lead_image.shape[:2]

    # First pass: extract all positions
    column_positions = {}
    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]
            if len(positions) <= text_filter:  # Filter text
                column_positions[col] = positions

    # Second pass: extract with directional aggregation
    signal_trace = np.zeros(width)
    direction_stats = {'up': 0, 'down': 0, 'flat': 0, 'filtered': 0}

    for col in range(width):
        if col not in column_positions:
            signal_trace[col] = np.nan
            direction_stats['filtered'] += 1
            continue

        positions = column_positions[col]

        # Determine direction by looking at recent trend
        # Collect valid previous values
        prev_values = []
        for i in range(1, lookback + 1):
            prev_col = col - i
            if prev_col >= 0 and prev_col in column_positions:
                # Use median of previous column for trend
                prev_values.append(np.median(column_positions[prev_col]))

        if len(prev_values) >= 2:
            # Calculate slope from previous values
            # If values are decreasing (y going down, signal going up), slope is negative
            # In image coords: smaller y = higher on screen = positive signal
            recent_slope = prev_values[0] - prev_values[-1]  # y_recent - y_old

            # Positive slope: y decreasing → signal going up → use MIN (top)
            # Negative slope: y increasing → signal going down → use MAX (bottom)

            slope_threshold = 2  # pixels

            if recent_slope > slope_threshold:
                # Signal going UP → capture peak (min y)
                signal_y = np.min(positions)
                direction_stats['up'] += 1
            elif recent_slope < -slope_threshold:
                # Signal going DOWN → capture valley (max y)
                signal_y = np.max(positions)
                direction_stats['down'] += 1
            else:
                # Flat → use median
                signal_y = np.median(positions)
                direction_stats['flat'] += 1
        else:
            # Not enough history, use median
            signal_y = np.median(positions)
            direction_stats['flat'] += 1

        signal_trace[col] = baseline_y - signal_y

    # Interpolate NaN
    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )

    return signal_trace, direction_stats


def extract_lead_with_offset(row_data, image, px_per_mm, leftmost_grid_x, offset_mm):
    y_start = row_data['y_start']
    y_end = row_data['y_end']
    x_start = row_data['x_start']
    x_end = row_data['x_end']
    row_image = image[y_start:y_end, x_start:x_end]
    row_width = x_end - x_start
    grid_offset = leftmost_grid_x - x_start
    cal_offset = int(offset_mm * px_per_mm)
    lead_width = int(60 * px_per_mm)
    lead_x_start_rel = grid_offset + cal_offset
    lead_x_end_rel = grid_offset + cal_offset + lead_width
    lead_x_start_rel = max(0, min(lead_x_start_rel, row_width))
    lead_x_end_rel = max(0, min(lead_x_end_rel, row_width))
    lead_image = row_image[:, lead_x_start_rel:lead_x_end_rel]
    return lead_image


# Load -0003
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

edges = cv2.Canny(img_preprocessed, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
vertical_lines = []
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 85 <= angle <= 95:
            vertical_lines.append((x1, y1, x2, y2))
leftmost_grid_x = min([min(x1, x2) for x1, y1, x2, y2 in vertical_lines]) if vertical_lines else 0

rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
px_per_mm = img.shape[1] / 280.0

df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("DIRECTIONAL EXTRACTION: MIN FOR UP, MAX FOR DOWN")
print("=" * 70)
print()

# Test different lookback windows and slope thresholds
configs = [
    {'lookback': 2, 'name': 'lookback=2'},
    {'lookback': 3, 'name': 'lookback=3'},
    {'lookback': 4, 'name': 'lookback=4'},
    {'lookback': 5, 'name': 'lookback=5'},
]

results = []

for config in configs:
    lead_image = extract_lead_with_offset(rows[0], img, px_per_mm, leftmost_grid_x, 15)
    baseline_y = extract_baseline_from_pulse(lead_image)
    if baseline_y < 0:
        baseline_y = find_baseline(lead_image)

    signal_pixels, stats = extract_signal_directional(lead_image, baseline_y, 90, 20, config['lookback'])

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
        'name': config['name'],
        'lookback': config['lookback'],
        'snr_db': snr_db,
        'corr': corr,
        'rmse': rmse,
        'stats': stats,
        'signal': signal_padded,
        'lead_image': lead_image,
        'baseline_y': baseline_y
    })

    print(f"{config['name']:<20}: SNR={snr_db:6.2f} dB, Corr={corr:.4f}")
    print(f"  Direction: {stats['up']} up, {stats['down']} down, {stats['flat']} flat")

print()
print("=" * 70)
print("RESULTS")
print("=" * 70)
results_sorted = sorted(results, key=lambda x: x['snr_db'], reverse=True)

for i, r in enumerate(results_sorted):
    print(f"{i+1}. {r['name']:<20} {r['snr_db']:6.2f} dB, Corr={r['corr']:.4f}")

print()
print(f"Previous best (median only): 6.90 dB")
print(f"Baseline (-0001): 13.60 dB")
best = results_sorted[0]
print(f"New best: {best['snr_db']:.2f} dB")

if best['snr_db'] > 6.90:
    print(f"✓ IMPROVEMENT: +{best['snr_db'] - 6.90:.2f} dB!")
else:
    print(f"✗ Still at {best['snr_db']:.2f} dB")

# Visualize best
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

ax = axes[0]
ax.imshow(cv2.cvtColor(best['lead_image'], cv2.COLOR_BGR2RGB))
ax.axhline(best['baseline_y'], color='red', linewidth=2, linestyle='--', label='Baseline')
ax.set_title(f"Best: {best['name']}", fontweight='bold')
ax.legend()

ax = axes[1]
time = np.arange(len(gt_signal)) / 1025
ax.plot(time[:1500], best['signal'][:1500], 'b-', linewidth=1, alpha=0.7, label='Extracted')
ax.plot(time[:1500], gt_signal[:1500], 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
ax.set_title(f"SNR={best['snr_db']:.2f} dB, Corr={best['corr']:.4f}", fontweight='bold')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig('outputs/test_0003_directional_extraction.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/test_0003_directional_extraction.png")
