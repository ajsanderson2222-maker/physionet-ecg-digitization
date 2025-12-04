#!/usr/bin/env python3
"""
Fix -0003 extraction with:
1. Proper calibration from grid spacing (39px = 5mm)
2. Adaptive aggregation: median for normal trace, min/max for spikes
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


def extract_signal_adaptive(lead_image, baseline_y, threshold, spike_threshold=10, text_filter=20):
    """
    Adaptive aggregation:
    - Small vertical spread (<spike_threshold): use MEDIAN (normal trace)
    - Large vertical spread (>=spike_threshold): use MIN/MAX (capture spike extremes)
    """
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    adaptive_stats = {'median': 0, 'minmax': 0, 'filtered': 0}

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]

            # Filter text
            if len(positions) > text_filter:
                signal_trace[col] = np.nan
                adaptive_stats['filtered'] += 1
                continue

            # Check vertical spread
            y_min, y_max = np.min(positions), np.max(positions)
            spread = y_max - y_min

            if spread >= spike_threshold:
                # Large vertical segment - use MIN/MAX
                # Determine if this is an upward spike (min) or downward spike (max)
                # Use the one farther from baseline
                dist_to_min = abs(baseline_y - y_min)
                dist_to_max = abs(baseline_y - y_max)

                if dist_to_min > dist_to_max:
                    # Upward spike - use min (top)
                    signal_y = y_min
                else:
                    # Downward spike - use max (bottom)
                    signal_y = y_max

                adaptive_stats['minmax'] += 1
            else:
                # Normal trace - use median
                signal_y = np.median(positions)
                adaptive_stats['median'] += 1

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

    return signal_trace, adaptive_stats


def extract_lead_with_offset(row_data, image, px_per_mm, leftmost_grid_x, offset_mm):
    """Extract Lead I with configurable offset from grid line"""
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

# Find leftmost grid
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

# FIX 1: Use grid spacing for calibration
# Grid spacing detected: 39 pixels
# Standard ECG grid: 5mm (large squares)
# Therefore: 39 pixels = 5mm → px_per_mm = 39/5 = 7.8
grid_spacing = grid_result['h_spacing']  # Should be ~39
px_per_mm_from_grid = grid_spacing / 5.0  # 5mm per large square

px_per_mm_from_width = img.shape[1] / 280.0  # Previous method

print("=" * 70)
print("ADAPTIVE AGGREGATION WITH PROPER CALIBRATION")
print("=" * 70)
print()
print("Calibration comparison:")
print(f"  From image width: {px_per_mm_from_width:.6f} px/mm")
print(f"  From grid spacing: {px_per_mm_from_grid:.6f} px/mm ({grid_spacing:.1f} px / 5mm)")
print(f"  Difference: {abs(px_per_mm_from_grid - px_per_mm_from_width):.6f} px/mm")
print()

df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

# Test with both calibrations and different spike thresholds
configs = [
    # Grid-based calibration
    {'px_per_mm': px_per_mm_from_grid, 'spike_thresh': 8, 'name': 'Grid calib, spike_thresh=8'},
    {'px_per_mm': px_per_mm_from_grid, 'spike_thresh': 10, 'name': 'Grid calib, spike_thresh=10'},
    {'px_per_mm': px_per_mm_from_grid, 'spike_thresh': 12, 'name': 'Grid calib, spike_thresh=12'},
    {'px_per_mm': px_per_mm_from_grid, 'spike_thresh': 15, 'name': 'Grid calib, spike_thresh=15'},

    # Width-based for comparison
    {'px_per_mm': px_per_mm_from_width, 'spike_thresh': 10, 'name': 'Width calib, spike_thresh=10'},
]

results = []

for config in configs:
    px_per_mm = config['px_per_mm']

    lead_image = extract_lead_with_offset(rows[0], img, px_per_mm, leftmost_grid_x, 15)

    baseline_y = extract_baseline_from_pulse(lead_image)
    if baseline_y < 0:
        baseline_y = find_baseline(lead_image)

    signal_pixels, stats = extract_signal_adaptive(lead_image, baseline_y, 90, config['spike_thresh'], 20)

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
        'px_per_mm': px_per_mm,
        'spike_thresh': config['spike_thresh'],
        'snr_db': snr_db,
        'corr': corr,
        'rmse': rmse,
        'stats': stats,
        'signal': signal_padded,
        'lead_image': lead_image,
        'baseline_y': baseline_y
    })

    print(f"{config['name']:<35}: SNR={snr_db:6.2f} dB, Corr={corr:.4f}")
    print(f"  Aggregation: {stats['median']} median, {stats['minmax']} min/max, {stats['filtered']} filtered")

print()
print("=" * 70)
print("RESULTS RANKED BY SNR")
print("=" * 70)
results_sorted = sorted(results, key=lambda x: x['snr_db'], reverse=True)

for i, r in enumerate(results_sorted):
    print(f"{i+1}. {r['name']:<35} {r['snr_db']:6.2f} dB, Corr={r['corr']:.4f}")

print()
print(f"Previous best (width calib, median only): 6.90 dB")
print(f"Baseline (-0001): 13.60 dB")
best = results_sorted[0]
print(f"New best: {best['snr_db']:.2f} dB")

if best['snr_db'] > 6.90:
    print(f"✓ IMPROVEMENT: +{best['snr_db'] - 6.90:.2f} dB!")
else:
    print(f"✗ Worse by {6.90 - best['snr_db']:.2f} dB")

print(f"Gap to -0001: {13.60 - best['snr_db']:.2f} dB")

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
plt.savefig('outputs/test_0003_adaptive_aggregation.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/test_0003_adaptive_aggregation.png")
