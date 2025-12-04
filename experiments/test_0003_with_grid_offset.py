#!/usr/bin/env python3
"""
Test -0003 extraction using the leftmost grid line as reference
This should skip the border and calibration pulse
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


def extract_signal_with_threshold(lead_image, baseline_y, threshold, text_filter=50):
    """Extract with configurable threshold"""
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


def split_row_with_grid_offset(row_data, image, px_per_mm, leftmost_grid_x):
    """
    Modified lead extraction that uses leftmost grid line as reference

    Standard ECG layout from leftmost grid line:
    - 10mm: 2 blank grid squares
    - 5mm: calibration pulse
    - Then the 4 leads start (60mm each)
    """
    y_start = row_data['y_start']
    y_end = row_data['y_end']
    x_start = row_data['x_start']
    x_end = row_data['x_end']
    lead_names = row_data['lead_names']
    num_leads = len(lead_names)

    # Extract row image
    row_image = image[y_start:y_end, x_start:x_end]
    row_width = x_end - x_start

    # Offset all boundaries by the leftmost grid position relative to x_start
    grid_offset = leftmost_grid_x - x_start

    print(f"  Grid offset: {grid_offset} pixels (leftmost grid at {leftmost_grid_x}, row starts at {x_start})")

    # From the grid line, skip 15mm (10mm blank + 5mm cal pulse)
    cal_pulse_offset = int(15 * px_per_mm)  # 15mm after grid line
    print(f"  Cal pulse offset: {cal_pulse_offset} pixels (15mm)")

    # Lead width is 60mm
    lead_width = int(60 * px_per_mm)  # 480px at 8 px/mm

    leads = []
    for i, lead_name in enumerate(lead_names):
        # Start from grid_offset + cal_pulse_offset + i*lead_width
        lead_x_start_rel = grid_offset + cal_pulse_offset + int(i * lead_width)
        lead_x_end_rel = grid_offset + cal_pulse_offset + int((i + 1) * lead_width)

        # Make sure we don't go out of bounds
        lead_x_start_rel = max(0, min(lead_x_start_rel, row_width))
        lead_x_end_rel = max(0, min(lead_x_end_rel, row_width))

        lead_image = row_image[:, lead_x_start_rel:lead_x_end_rel]

        leads.append({
            'lead_name': lead_name,
            'image': lead_image,
            'x_start_abs': x_start + lead_x_start_rel,
            'x_end_abs': x_start + lead_x_end_rel
        })

    return leads


# Load -0003
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

# Find leftmost vertical grid line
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

print("=" * 70)
print("TESTING -0003 WITH GRID OFFSET")
print("=" * 70)
print(f"\nLeftmost grid line: x = {leftmost_grid_x}")

# Detect rows
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
print(f"Detected {len(rows)} rows")

# Use image width for px_per_mm calibration (standard ECG is 280mm wide)
px_per_mm = img.shape[1] / 280.0
print(f"Calibration from image width: {px_per_mm:.3f} px/mm")
print(f"Grid spacing: {grid_result['h_spacing']:.1f} pixels")

# Extract Lead I with grid offset
print(f"\nExtracting Lead I from row 0...")
leads = split_row_with_grid_offset(rows[0], img, px_per_mm, leftmost_grid_x)
lead_image = leads[0]['image']

print(f"Lead I image: {lead_image.shape[1]} x {lead_image.shape[0]} pixels")

# Get baseline
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)
print(f"Baseline: y={baseline_y:.1f}")

# Extract signal with threshold 90
signal_pixels = extract_signal_with_threshold(lead_image, baseline_y, threshold=90, text_filter=50)

non_zero = np.sum(np.abs(signal_pixels) > 0.01)
print(f"Signal columns: {non_zero} / {len(signal_pixels)}")

# Convert to mV and resample
px_per_mv = px_per_mm * 10
signal_mv = signal_pixels / px_per_mv

mm_per_pixel = 1.0 / px_per_mm
mm_total = len(signal_mv) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * 1025)

print(f"Time: {mm_total:.1f} mm = {seconds_total:.3f} s = {samples_from_image} samples")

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

print(f"\nResults:")
print(f"  SNR: {snr_db:.2f} dB")
print(f"  Correlation: {corr:.4f}")
print(f"  RMSE: {rmse:.4f} mV")
print()
print(f"Baseline (-0001): 13.60 dB")

if snr_db > 13.60:
    print(f"✓ -0003 IS BETTER by +{snr_db - 13.60:.2f} dB!")
else:
    print(f"✗ Still worse by {13.60 - snr_db:.2f} dB")

# Visualize
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

ax = axes[0]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')
ax.set_title(f'Lead I with Grid Offset | {lead_image.shape[1]}x{lead_image.shape[0]}', fontweight='bold')
ax.legend()

ax = axes[1]
time = np.arange(len(gt_signal)) / 1025
ax.plot(time[:1500], signal_padded[:1500], 'b-', linewidth=1, alpha=0.7, label='Extracted')
ax.plot(time[:1500], gt_signal[:1500], 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
ax.set_title(f'SNR={snr_db:.2f} dB, Corr={corr:.4f}', fontweight='bold')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig('outputs/test_0003_with_grid_offset.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/test_0003_with_grid_offset.png")
