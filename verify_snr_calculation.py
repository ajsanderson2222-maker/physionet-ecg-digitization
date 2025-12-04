#!/usr/bin/env python3
"""
Verify our SNR calculation matches the competition exactly
Also check what SNR we'd get with PERFECT extraction (GT vs GT)
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
import scipy.signal
import scipy.optimize


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    """Exact copy from competition notebook"""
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


def compute_power(label: np.ndarray, prediction: np.ndarray):
    """Exact copy from competition"""
    prediction[~np.isfinite(prediction)] = 0
    noise = label - prediction
    p_signal = np.sum(label**2)
    p_noise = np.sum(noise**2)
    return p_signal, p_noise


def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int = 1025) -> float:
    """Exact copy from competition"""
    MAX_TIME_SHIFT = 0.2
    PERFECT_SCORE = 1e6

    max_shift_samples = int(sampling_frequency * MAX_TIME_SHIFT)
    aligned_pred = align_signals(label, prediction, max_shift_samples)

    p_signal, p_noise = compute_power(label, aligned_pred)

    if p_noise == 0:
        snr = PERFECT_SCORE
    elif p_signal == 0:
        snr = 0
    else:
        snr = min((p_signal / p_noise), PERFECT_SCORE)

    return snr


# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:2562]

print("=" * 70)
print("SNR CALCULATION VERIFICATION")
print("=" * 70)
print()

# Test 1: Perfect signal (GT vs GT)
print("Test 1: Perfect extraction (GT vs GT)")
snr_perfect = compute_snr(gt_signal, gt_signal.copy(), 1025)
snr_perfect_db = 10 * np.log10(snr_perfect) if snr_perfect > 0 else -384
print(f"  SNR: {snr_perfect:.2f} ({snr_perfect_db:.2f} dB)")
print(f"  Expected: 1e6 (60.00 dB) for perfect")
print()

# Test 2: GT with small noise
print("Test 2: GT + small Gaussian noise (std=0.01 mV)")
noisy_signal = gt_signal + np.random.normal(0, 0.01, len(gt_signal))
snr_noisy = compute_snr(gt_signal, noisy_signal, 1025)
snr_noisy_db = 10 * np.log10(snr_noisy)
print(f"  SNR: {snr_noisy:.2f} ({snr_noisy_db:.2f} dB)")
print()

# Test 3: GT with time shift only
print("Test 3: GT with 10-sample time shift (no amplitude error)")
shifted_signal = np.roll(gt_signal, 10)
snr_shifted = compute_snr(gt_signal, shifted_signal, 1025)
snr_shifted_db = 10 * np.log10(snr_shifted)
print(f"  SNR: {snr_shifted:.2f} ({snr_shifted_db:.2f} dB)")
print(f"  (Alignment should correct for this)")
print()

# Test 4: Our actual extraction
print("Test 4: Our current extraction")
import cv2
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline
from calibration_pulse_detector import extract_baseline_from_pulse
from scipy import interpolate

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

signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv = signal_pixels / px_per_mv

mm_per_pixel = 1.0 / px_per_mm
seconds_total = len(signal_mv) * mm_per_pixel / 25.0
samples_from_image = int(seconds_total * 1025)

x_old = np.linspace(0, 1, len(signal_mv))
x_new = np.linspace(0, 1, samples_from_image)
interp_func = interpolate.interp1d(x_old, signal_mv, kind='cubic', bounds_error=False, fill_value='extrapolate')
signal_resampled = interp_func(x_new)

if len(signal_resampled) < 2562:
    signal_padded = np.pad(signal_resampled, (0, 2562 - len(signal_resampled)), mode='edge')
else:
    signal_padded = signal_resampled[:2562]

snr_ours = compute_snr(gt_signal, signal_padded, 1025)
snr_ours_db = 10 * np.log10(snr_ours)
print(f"  SNR: {snr_ours:.2f} ({snr_ours_db:.2f} dB)")
print()

print("=" * 70)
print("ANALYSIS")
print("=" * 70)
print()
print(f"Our score:        {snr_ours_db:.2f} dB")
print(f"Leader score:     21.00 dB")
print(f"Gap:              {21.0 - snr_ours_db:.2f} dB")
print()
print("What would explain 21 dB?")
print(f"  If leader has RMSE = 0.02 mV: SNR ~ {10*np.log10(np.sum(gt_signal**2) / (len(gt_signal) * 0.02**2)):.1f} dB")
print(f"  If leader has RMSE = 0.01 mV: SNR ~ {10*np.log10(np.sum(gt_signal**2) / (len(gt_signal) * 0.01**2)):.1f} dB")
print(f"  Our RMSE: 0.0392 mV")
