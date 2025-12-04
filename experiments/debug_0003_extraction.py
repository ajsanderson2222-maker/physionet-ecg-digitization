#!/usr/bin/env python3
"""
Debug why -0003 extraction gives negative correlation
The trace looks very clear, so something else must be wrong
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


def extract_signal_with_threshold(lead_image, baseline_y, threshold, text_filter=20):
    """Extract with configurable RGB threshold"""
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    for col in range(width):
        column_bgr = lead_image[:, col, :]
        b, g, r = column_bgr[:,0], column_bgr[:,1], column_bgr[:,2]
        black_mask = (r < threshold) & (g < threshold) & (b < threshold)

        if np.any(black_mask):
            positions = np.where(black_mask)[0]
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

print("=" * 70)
print("DEBUGGING -0003 EXTRACTION")
print("=" * 70)
print()

# Try multiple calibrations
calibrations_to_test = [
    ('Image width', img.shape[1] / 280.0),
    ('Grid spacing', grid_result.get('vertical_spacing', img.shape[1] / 280.0) if grid_result else img.shape[1] / 280.0),
    ('Manual 7.6', 7.6),
    ('From -0001', 7.895),
]

df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

best_result = None
best_snr = -1000

for calib_name, px_per_mm in calibrations_to_test:
    print(f"\n{'='*70}")
    print(f"Testing calibration: {calib_name} = {px_per_mm:.3f} px/mm")
    print('='*70)

    row_0 = rows[0]
    leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
    lead_image = leads[0]['image']

    print(f"Lead I: {lead_image.shape[1]} x {lead_image.shape[0]} pixels")

    # Get baseline
    baseline_y = extract_baseline_from_pulse(lead_image)
    if baseline_y < 0:
        baseline_y = find_baseline(lead_image)
    print(f"Baseline: y={baseline_y:.1f}")

    # Extract with threshold 90 (middle of 70-90 range)
    signal_pixels = extract_signal_with_threshold(lead_image, baseline_y, threshold=90, text_filter=50)

    non_zero = np.sum(np.abs(signal_pixels) > 0.01)
    print(f"Columns with signal: {non_zero} / {len(signal_pixels)} ({100*non_zero/len(signal_pixels):.1f}%)")
    print(f"Signal pixel range: [{signal_pixels.min():.1f}, {signal_pixels.max():.1f}]")

    if non_zero < 100:
        print("Too few columns - skipping")
        continue

    # Convert to mV
    px_per_mv = px_per_mm * 10
    signal_mv = signal_pixels / px_per_mv
    print(f"Signal mV range: [{signal_mv.min():.3f}, {signal_mv.max():.3f}]")

    # Resample
    mm_per_pixel = 1.0 / px_per_mm
    mm_total = len(signal_mv) * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    print(f"Time: {mm_total:.1f} mm = {seconds_total:.3f} s = {samples_from_image} samples")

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

    # SNR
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

    max_shift_samples = int(1025 * 0.2)
    aligned_pred = align_signals(gt_signal, signal_padded, max_shift_samples)
    prediction = aligned_pred.copy()
    prediction[~np.isfinite(prediction)] = 0
    noise = gt_signal - prediction
    p_signal, p_noise = np.sum(gt_signal**2), np.sum(noise**2)
    if p_noise == 0:
        snr = 1e6
    else:
        snr = min((p_signal / p_noise), 1e6) if p_signal > 0 else 0
    snr_db = 10 * np.log10(snr) if snr > 0 else -384

    print(f"\nResults:")
    print(f"  SNR: {snr_db:.2f} dB")
    print(f"  Correlation: {corr:.4f}")
    print(f"  RMSE: {rmse:.4f} mV")

    if snr_db > best_snr:
        best_snr = snr_db
        best_result = {
            'calib_name': calib_name,
            'px_per_mm': px_per_mm,
            'snr_db': snr_db,
            'corr': corr,
            'signal_padded': signal_padded,
            'lead_image': lead_image,
            'baseline_y': baseline_y
        }

print()
print("=" * 70)
print("BEST RESULT")
print("=" * 70)
if best_result:
    print(f"Calibration: {best_result['calib_name']} = {best_result['px_per_mm']:.3f} px/mm")
    print(f"SNR: {best_result['snr_db']:.2f} dB")
    print(f"Correlation: {best_result['corr']:.4f}")
    print()
    print(f"Baseline (-0001 image): 13.60 dB")

    if best_result['snr_db'] > 13.60:
        print(f"✓ -0003 IS BETTER by +{best_result['snr_db'] - 13.60:.2f} dB!")
    else:
        print(f"✗ -0001 is still better by +{13.60 - best_result['snr_db']:.2f} dB")

    # Visualize
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    ax = axes[0]
    ax.imshow(cv2.cvtColor(best_result['lead_image'], cv2.COLOR_BGR2RGB))
    ax.axhline(best_result['baseline_y'], color='red', linewidth=2, linestyle='--', label='Baseline')
    ax.set_title(f'Lead I from -0003 | {best_result["calib_name"]} calibration', fontweight='bold')
    ax.legend()

    ax = axes[1]
    time = np.arange(len(gt_signal)) / 1025
    ax.plot(time[:1500], best_result['signal_padded'][:1500], 'b-', linewidth=1, alpha=0.7, label='Extracted')
    ax.plot(time[:1500], gt_signal[:1500], 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
    ax.set_title(f'Best result: SNR={best_result["snr_db"]:.2f} dB, Corr={best_result["corr"]:.4f}',
                 fontweight='bold')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (mV)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig('outputs/debug_0003_best.png', dpi=150, bbox_inches='tight')
    print("\nSaved: outputs/debug_0003_best.png")
