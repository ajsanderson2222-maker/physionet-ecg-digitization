#!/usr/bin/env python3
"""
Test different px/mm calibration values to find optimal correlation
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline, smooth_and_clean_signal, resample_signal
from calibration_pulse_detector import extract_baseline_from_pulse

# Load and process image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Load ground truth
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

# Test range of px/mm values
# Start around 7.857 (2200/280) and test nearby values
px_per_mm_values = np.linspace(7.7, 8.0, 61)  # Test 61 values from 7.7 to 8.0

results = []

print("Testing px/mm values...")
print(f"{'px/mm':<10} {'Correlation':<12} {'RMSE (mV)':<12}")
print("-" * 35)

for px_per_mm in px_per_mm_values:
    # Extract Lead I
    row_0 = rows[0]
    leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
    lead_i = leads[0]
    lead_image = lead_i['image']

    # Get baseline
    baseline_y = extract_baseline_from_pulse(lead_image)
    if baseline_y < 0:
        baseline_y = find_baseline(lead_image)

    # Extract signal (in pixels)
    signal_pixels = extract_signal_column_min(lead_image, baseline_y)
    signal_pixels = smooth_and_clean_signal(signal_pixels)

    # Convert to millivolts
    px_per_mv = px_per_mm * 10
    signal_mv_pixels = signal_pixels / px_per_mv

    # Convert pixels to time samples at 1025 Hz
    mm_per_pixel = 1.0 / px_per_mm
    mm_total = len(signal_mv_pixels) * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    # Resample
    signal_mv_resampled = resample_signal(signal_mv_pixels, samples_from_image)

    # Pad to target
    if len(signal_mv_resampled) < target_samples:
        pad_length = target_samples - len(signal_mv_resampled)
        signal_mv_padded = np.pad(signal_mv_resampled, (0, pad_length), mode='edge')
    else:
        signal_mv_padded = signal_mv_resampled[:target_samples]

    # Calculate metrics
    correlation = np.corrcoef(signal_mv_padded, gt_signal)[0, 1]
    rmse = np.sqrt(np.mean((signal_mv_padded - gt_signal) ** 2))

    results.append({
        'px_per_mm': px_per_mm,
        'correlation': correlation,
        'rmse': rmse
    })

    print(f"{px_per_mm:<10.5f} {correlation:<12.6f} {rmse:<12.6f}")

# Find best correlation
results_df = pd.DataFrame(results)
best_idx = results_df['correlation'].idxmax()
best_result = results_df.iloc[best_idx]

print("\n" + "=" * 35)
print(f"Best px/mm: {best_result['px_per_mm']:.6f}")
print(f"Correlation: {best_result['correlation']:.6f}")
print(f"RMSE: {best_result['rmse']:.6f} mV")
print("=" * 35)

# Plot results
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(results_df['px_per_mm'], results_df['correlation'], 'b-', linewidth=2)
ax1.axvline(best_result['px_per_mm'], color='r', linestyle='--',
            label=f"Best: {best_result['px_per_mm']:.5f} px/mm")
ax1.axvline(2200/280, color='g', linestyle=':', alpha=0.5,
            label=f"Theoretical: {2200/280:.5f} px/mm")
ax1.set_xlabel('Pixels per mm', fontsize=12)
ax1.set_ylabel('Correlation', fontsize=12)
ax1.set_title('Correlation vs Calibration Value', fontweight='bold', fontsize=14)
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(results_df['px_per_mm'], results_df['rmse'], 'r-', linewidth=2)
ax2.axvline(best_result['px_per_mm'], color='r', linestyle='--',
            label=f"Best: {best_result['px_per_mm']:.5f} px/mm")
ax2.axvline(2200/280, color='g', linestyle=':', alpha=0.5,
            label=f"Theoretical: {2200/280:.5f} px/mm")
ax2.set_xlabel('Pixels per mm', fontsize=12)
ax2.set_ylabel('RMSE (mV)', fontsize=12)
ax2.set_title('RMSE vs Calibration Value', fontweight='bold', fontsize=14)
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('outputs/calibration_optimization.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/calibration_optimization.png")
