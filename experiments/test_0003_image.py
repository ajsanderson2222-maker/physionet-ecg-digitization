#!/usr/bin/env python3
"""
Test extraction on -0003 image for patient 1457768453
Check if it has different characteristics than -0001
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


# Load -0003 image
print("=" * 70)
print("ANALYZING IMAGE 1457768453-0003.png")
print("=" * 70)
print()

img = cv2.imread('data/train/1457768453/1457768453-0003.png')
print(f"Image size: {img.shape[1]} x {img.shape[0]} pixels ({img.shape[1]*img.shape[0]/1e6:.1f} MP)")

# Sample some pixels to understand trace colors
sample_y, sample_x = img.shape[0] // 2, img.shape[1] // 2
sample_region = img[sample_y-50:sample_y+50, sample_x-50:sample_x+50]

# Find darkest pixels in sample region
b, g, r = sample_region[:,:,0], sample_region[:,:,1], sample_region[:,:,2]
brightness = r.astype(np.int32) + g.astype(np.int32) + b.astype(np.int32)
dark_pixels = brightness < 120
num_dark = np.sum(dark_pixels)

print(f"\nSample region (100x100 at center):")
print(f"  Dark pixels (RGB sum < 120): {num_dark} / {100*100} ({100*num_dark/10000:.1f}%)")

if num_dark > 0:
    dark_r = r[dark_pixels]
    dark_g = g[dark_pixels]
    dark_b = b[dark_pixels]
    print(f"  Dark pixel RGB ranges:")
    print(f"    R: [{dark_r.min()}, {dark_r.max()}], mean={dark_r.mean():.1f}")
    print(f"    G: [{dark_g.min()}, {dark_g.max()}], mean={dark_g.mean():.1f}")
    print(f"    B: [{dark_b.min()}, {dark_b.max()}], mean={dark_b.mean():.1f}")

# Test different thresholds
print(f"\nPixel detection with different thresholds (full image):")
thresholds = [40, 60, 80, 100, 120]
for thresh in thresholds:
    b, g, r = img[:,:,0], img[:,:,1], img[:,:,2]
    mask = (r < thresh) & (g < thresh) & (b < thresh)
    num_detected = np.sum(mask)
    pct = 100 * num_detected / (img.shape[0] * img.shape[1])
    print(f"  Threshold < {thresh:3d}: {num_detected:7d} pixels ({pct:.3f}%)")

print()

# Try preprocessing and extraction
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

if grid_result is None:
    print("Grid detection failed: returned None")
    # Use default calibration
    px_per_mm_from_grid = img.shape[1] / 280.0
    print(f"Using default calibration from image width: {px_per_mm_from_grid:.3f} px/mm")
    rows = []
else:
    print(f"Grid detected: {grid_result.get('vertical_spacing', 'N/A')} px/mm vertical, {grid_result.get('horizontal_spacing', 'N/A')} px/mm horizontal")

    # Estimate px/mm from grid or image width
    if 'vertical_spacing' in grid_result:
        px_per_mm_from_grid = grid_result['vertical_spacing']
        print(f"Estimated calibration from grid: {px_per_mm_from_grid:.3f} px/mm")
    else:
        px_per_mm_from_grid = img.shape[1] / 280.0
        print(f"Using calibration from image width: {px_per_mm_from_grid:.3f} px/mm")

# Try row detection
if grid_result is not None:
    rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
    print(f"Detected {len(rows)} rows")

    if len(rows) > 0:
        # Test with grid-based calibration
        px_per_mm = px_per_mm_from_grid
        row_0 = rows[0]
        leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)

        if len(leads) > 0:
            lead_image = leads[0]['image']
            print(f"\nLead I image: {lead_image.shape[1]} x {lead_image.shape[0]} pixels")

            # Check baseline
            baseline_y = extract_baseline_from_pulse(lead_image)
            if baseline_y < 0:
                baseline_y = find_baseline(lead_image)
            print(f"Baseline: y={baseline_y:.1f}")

            # Extract signal with current method (threshold < 40)
            signal_pixels = extract_signal_column_min(lead_image, baseline_y)

            # Count how many non-zero pixels we got
            non_zero = np.sum(np.abs(signal_pixels) > 0.01)
            print(f"Extracted signal: {non_zero} / {len(signal_pixels)} columns have signal ({100*non_zero/len(signal_pixels):.1f}%)")
            print(f"Signal pixel range: [{signal_pixels.min():.1f}, {signal_pixels.max():.1f}]")

            if non_zero > 100:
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

                target_samples = 2562
                if len(signal_resampled) < target_samples:
                    signal_padded = np.pad(signal_resampled, (0, target_samples - len(signal_resampled)), mode='edge')
                else:
                    signal_padded = signal_resampled[:target_samples]

                # Load GT
                df = pd.read_csv('data/train/1457768453/1457768453.csv')
                gt_signal = df['I'].dropna().values[:target_samples]

                # Metrics
                corr = np.corrcoef(signal_padded, gt_signal)[0, 1]
                rmse = np.sqrt(np.mean((signal_padded - gt_signal) ** 2))
                snr = compute_snr(gt_signal, signal_padded, 1025)
                snr_db = 10 * np.log10(snr) if snr > 0 else -384

                print(f"\nMetrics on -0003 image:")
                print(f"  SNR: {snr_db:.2f} dB")
                print(f"  Correlation: {corr:.4f}")
                print(f"  RMSE: {rmse:.4f} mV")
                print()
                print(f"Baseline (image -0001): 13.60 dB")

                if snr_db > 13.60:
                    print(f"✓ BETTER by +{snr_db - 13.60:.2f} dB!")
                else:
                    print(f"✗ Worse by {snr_db - 13.60:.2f} dB")

                # Create visualization
                fig, axes = plt.subplots(2, 1, figsize=(16, 8))

                ax = axes[0]
                ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
                ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')
                ax.set_title(f'Lead I from -0003 image | {lead_image.shape[1]}x{lead_image.shape[0]}', fontweight='bold')
                ax.legend()

                ax = axes[1]
                time = np.arange(len(gt_signal)) / 1025
                ax.plot(time[:1000], signal_padded[:1000], 'b-', linewidth=1, alpha=0.7, label='Extracted')
                ax.plot(time[:1000], gt_signal[:1000], 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
                ax.set_title(f'Signal Comparison (first 1s) | SNR={snr_db:.2f} dB', fontweight='bold')
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Amplitude (mV)')
                ax.grid(True, alpha=0.3)
                ax.legend()

                plt.tight_layout()
                plt.savefig('outputs/test_0003_image.png', dpi=150, bbox_inches='tight')
                print("\nSaved: outputs/test_0003_image.png")
            else:
                print("ERROR: Very few pixels extracted!")
        else:
            print("ERROR: No leads detected")
