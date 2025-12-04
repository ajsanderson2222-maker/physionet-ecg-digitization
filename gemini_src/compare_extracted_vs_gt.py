#!/usr/bin/env python3
"""
Compare extracted signal vs ground truth with overlay, using direct page dimension calibration.
Testing preprocessing steps for smoothing.
"""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.optimize
from advanced_preprocessing import preprocess_degraded_aggressive # Original preprocess
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline, smooth_and_clean_signal, resample_signal
from calibration_pulse_detector import extract_baseline_from_pulse

# --- Competition SNR metric functions (copied) ---
def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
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

def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int) -> float:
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

# --- Main execution ---

# 1. Load image and metadata
img = cv2.imread('../data/train/11842146/11842146-0001.png')
df_gt = pd.read_csv('../data/train/11842146/11842146.csv')
gt_signal_full = df_gt['I'].dropna().values
df_meta = pd.read_csv('../data/train.csv')
sampling_frequency = df_meta[df_meta['id'] == 11842146]['fs'].iloc[0]

# 2. Preprocessing (using original preprocess_degraded_aggressive)
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)

# 3. Dynamic calibration based on known page dimensions
KNOWN_PAGE_WIDTH_MM = 280.0
page_width_pixels = img_preprocessed.shape[1]
pixel_per_mm = page_width_pixels / KNOWN_PAGE_WIDTH_MM
pixel_per_mv = pixel_per_mm * 10 # 10mm = 1mV

print(f"\nDynamically calculated calibration: {pixel_per_mm:.3f} px/mm ({pixel_per_mv:.3f} px/mV)")

# 4. Row and Lead extraction from original image
dummy_grid_result = {
    'pixels_per_mm': pixel_per_mm,
    'mv_to_pixel': pixel_per_mv,
    'h_lines': [],
    'v_lines': []
}

rows = detect_ecg_rows_by_waveform(img, dummy_grid_result, debug=False)
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=pixel_per_mm)
lead_i = leads[0]
lead_image = lead_i['image']

# 5. Signal extraction
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)
signal_pixels_raw = extract_signal_column_min(lead_image, baseline_y, debug=True, record_id="11842146", lead_name="I")

# Add smoothing step
signal_pixels_smoothed = smooth_and_clean_signal(signal_pixels_raw)

signal_mv_pixels = signal_pixels_smoothed / pixel_per_mv

# 6. Resampling and Padding
mm_per_pixel = 1.0 / pixel_per_mm
mm_total = len(signal_mv_pixels) * mm_per_pixel
seconds_total = mm_total / 25.0
samples_from_image = int(seconds_total * sampling_frequency)
signal_mv_resampled = resample_signal(signal_mv_pixels, samples_from_image)
target_samples = len(gt_signal_full)
if len(signal_mv_resampled) < target_samples:
    pad_length = target_samples - len(signal_mv_resampled)
    signal_mv_padded = np.pad(signal_mv_resampled, (0, pad_length), mode='edge')
else:
    signal_mv_padded = signal_mv_resampled[:target_samples]
gt_signal = gt_signal_full

# 7. Final Metrics
correlation = np.corrcoef(signal_mv_padded, gt_signal)[0, 1]
rmse = np.sqrt(np.mean((signal_mv_padded - gt_signal) ** 2))
snr = compute_snr(gt_signal, signal_mv_padded, sampling_frequency=sampling_frequency)
snr_db = 10 * np.log10(snr) if snr > 0 else -384

print("\n" + "="*80)
print("Metrics with Direct Page Dimension Calibration:")
print(f"  Correlation: {correlation:.3f}")
print(f"  RMSE: {rmse:.4f} mV")
print(f"  SNR: {snr:.2f} ({snr_db:.2f} dB)")
print("="*80)

# 8. Visualization
fig, axes = plt.subplots(3, 1, figsize=(16, 12))
time = np.arange(len(gt_signal)) / sampling_frequency
ax = axes[0]
ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax.set_title(f'Original Image with Lead I Box', fontweight='bold', fontsize=14)
y_start, y_end = row_0['y_start'], row_0['y_end']
x_start, x_end = lead_i['x_start'], lead_i['x_end']
rect = plt.Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                     edgecolor='red', facecolor='none', linewidth=2)
ax.add_patch(rect)

ax = axes[1]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}px')
ax.set_title(f'Isolated Lead I Image (Baseline at {baseline_y:.1f}px)', fontweight='bold', fontsize=12)
ax.legend()

ax = axes[2]
ax.plot(time, signal_mv_padded, 'b-', linewidth=1, alpha=0.7, label='Extracted (Direct Cal)')
ax.plot(time, gt_signal, 'r--', linewidth=1, alpha=0.7, label='Ground Truth')
ax.set_title(f'Direct Cal vs. GT | Corr={correlation:.3f}, RMSE={rmse:.4f} mV, SNR={snr_db:.2f} dB', fontweight='bold', fontsize=12)
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, time[-1])
plt.tight_layout()
plt.savefig('../outputs/direct_cal_vs_ground_truth.png', dpi=150, bbox_inches='tight')
print("\nSaved: ../outputs/direct_cal_vs_ground_truth.png")