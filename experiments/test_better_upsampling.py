#!/usr/bin/env python3
"""
Test upsampling methods that better preserve high frequencies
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

# Extract raw
signal_pixels = extract_signal_column_min(lead_image, baseline_y)
px_per_mv = px_per_mm * 10
signal_mv_raw = signal_pixels / px_per_mv

# Calculate target size
mm_per_pixel = 1.0 / px_per_mm
seconds_total = (len(signal_mv_raw) * mm_per_pixel) / 25.0
samples_from_image = int(seconds_total * 1025)
target_samples = 2562

# Load GT
df = pd.read_csv('data/train/1457768453/1457768453.csv')
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("TESTING UPSAMPLING METHODS")
print("=" * 70)
print(f"Upsampling from {len(signal_mv_raw)} to {samples_from_image} ({samples_from_image/len(signal_mv_raw):.2f}x)")
print()

results = []

# Method 1: scipy resample (uses FFT, preserves frequencies)
signal_fft = scipy.signal.resample(signal_mv_raw, samples_from_image)
if len(signal_fft) < target_samples:
    signal_fft_padded = np.pad(signal_fft, (0, target_samples - len(signal_fft)), mode='edge')
else:
    signal_fft_padded = signal_fft[:target_samples]
snr = compute_snr(gt_signal, signal_fft_padded, 1025)
results.append(('scipy.signal.resample (FFT)', snr, 10 * np.log10(snr)))
print(f"scipy.signal.resample (FFT): SNR = {10 * np.log10(snr):.2f} dB")

# Method 2: scipy resample_poly (polyphase filtering)
up_factor = samples_from_image
down_factor = len(signal_mv_raw)
from math import gcd
g = gcd(up_factor, down_factor)
up_factor //= g
down_factor //= g
signal_poly = scipy.signal.resample_poly(signal_mv_raw, up_factor, down_factor)
if len(signal_poly) < target_samples:
    signal_poly_padded = np.pad(signal_poly, (0, target_samples - len(signal_poly)), mode='edge')
else:
    signal_poly_padded = signal_poly[:target_samples]
snr = compute_snr(gt_signal, signal_poly_padded, 1025)
results.append(('scipy.signal.resample_poly', snr, 10 * np.log10(snr)))
print(f"scipy.signal.resample_poly: SNR = {10 * np.log10(snr):.2f} dB")

# Method 3: Cubic (current method)
x_old = np.linspace(0, 1, len(signal_mv_raw))
x_new = np.linspace(0, 1, samples_from_image)
interp_cubic = interpolate.interp1d(x_old, signal_mv_raw, kind='cubic', bounds_error=False, fill_value='extrapolate')
signal_cubic = interp_cubic(x_new)
if len(signal_cubic) < target_samples:
    signal_cubic_padded = np.pad(signal_cubic, (0, target_samples - len(signal_cubic)), mode='edge')
else:
    signal_cubic_padded = signal_cubic[:target_samples]
snr = compute_snr(gt_signal, signal_cubic_padded, 1025)
results.append(('interp1d cubic (current)', snr, 10 * np.log10(snr)))
print(f"interp1d cubic (current): SNR = {10 * np.log10(snr):.2f} dB")

# Method 4: Pchip (shape-preserving)
from scipy.interpolate import PchipInterpolator
x_points = np.linspace(0, 1, len(signal_mv_raw))
pchip = PchipInterpolator(x_points, signal_mv_raw)
signal_pchip = pchip(x_new)
if len(signal_pchip) < target_samples:
    signal_pchip_padded = np.pad(signal_pchip, (0, target_samples - len(signal_pchip)), mode='edge')
else:
    signal_pchip_padded = signal_pchip[:target_samples]
snr = compute_snr(gt_signal, signal_pchip_padded, 1025)
results.append(('Pchip (shape-preserving)', snr, 10 * np.log10(snr)))
print(f"Pchip (shape-preserving): SNR = {10 * np.log10(snr):.2f} dB")

# Method 5: Akima (passes through points, less oscillation)
from scipy.interpolate import Akima1DInterpolator
akima = Akima1DInterpolator(x_points, signal_mv_raw)
signal_akima = akima(x_new)
if len(signal_akima) < target_samples:
    signal_akima_padded = np.pad(signal_akima, (0, target_samples - len(signal_akima)), mode='edge')
else:
    signal_akima_padded = signal_akima[:target_samples]
snr = compute_snr(gt_signal, signal_akima_padded, 1025)
results.append(('Akima1D', snr, 10 * np.log10(snr)))
print(f"Akima1D: SNR = {10 * np.log10(snr):.2f} dB")

print()
print("=" * 70)
results.sort(key=lambda x: x[2], reverse=True)
print("BEST METHOD:")
print(f"  {results[0][0]}: {results[0][2]:.2f} dB")
print("=" * 70)
