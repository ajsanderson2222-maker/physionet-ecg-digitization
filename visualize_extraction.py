#!/usr/bin/env python3
"""
Visualize extracted signal vs ground truth
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import extract_all_leads, split_row_into_leads
from signal_extractor import extract_lead_signal, find_baseline
from calibration_pulse_detector import extract_baseline_from_pulse


# Test
test_record = "1457768453"
test_variant = "0001"
# test_lead will be set later based on which row we extract from

# Load image
img_path = f"data/train/{test_record}/{test_record}-{test_variant}.png"
img_original = cv2.imread(img_path)

# Process
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

# Skip perspective correction for clean images (it changes calibration)
# For variant -0001 images which are already straight, use original
corrected_preprocessed = img_preprocessed
corrected_original = img_original
updated_grid = grid_result

# If you need perspective correction for other variants:
# corrected_preprocessed, corrected_original, updated_grid = \
#     apply_grid_correction_to_pipeline(
#         img_preprocessed, img_original, grid_result,
#         margin=1, debug=False
#     )

rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)

# Extract from row 0 (phase I: 0.0-2.5s)
# Row 0 contains leads I, aVR, V1, V4
row_idx = 0
row_0 = rows[row_idx]
leads = split_row_into_leads(row_0, corrected_original, px_per_mm=updated_grid['pixels_per_mm'])
lead_i = leads[0]  # I is first in row 0

# Determine the time segment for this row
# Row 0: 0.0-2.5s (samples 0-2562) - Phase I
# Row 1: 2.5-5.0s (samples 2562-5124)
# Row 2: 5.0-7.5s (samples 5125-7687)
# Row 3: 7.5-10.0s (samples 7687-10249)
time_segment_start_samples = [0, 2562, 5125, 7687][row_idx]

lead_image = lead_i['image']

# Update test_lead to match what we're extracting
test_lead = 'I'

print(f"Lead {test_lead}")
print(f"  Image size: {lead_image.shape}")
print(f"  Lead width: {lead_image.shape[1]} pixels (should be 480px with new margins)")

# Find baseline (prefer calibration pulse method)
baseline_from_pulse = extract_baseline_from_pulse(lead_image)
if baseline_from_pulse > 0:
    baseline_y = baseline_from_pulse
    print(f"  Baseline: y={baseline_y:.1f} (from calibration pulse)")
else:
    baseline_y = find_baseline(lead_image)
    print(f"  Baseline: y={baseline_y:.1f} (from flat regions)")

# Extract signal - skip calibration pulse to match ground truth
# Ground truth is pure ECG data without calibration pulse
signal_px = extract_lead_signal({'image': lead_image}, updated_grid, target_samples=None, skip_calibration=True)
print(f"  Extracted: {len(signal_px)} pixels (after skipping calibration pulse)")

# Ground truth for this lead is exactly 2562 samples (2.5s)
# We should resample to match this exactly
target_samples = 2562
fs = 1025  # From metadata

print(f"  Target samples (from GT): {target_samples}")

# Resample to target sample count
from signal_extractor import resample_signal
signal_resampled = resample_signal(signal_px, target_samples)
print(f"  Resampled to: {len(signal_resampled)} samples")

# Load ground truth for same duration
gt_df = pd.read_csv(f"data/train/{test_record}/{test_record}.csv")

# Lead I only has data for first 2.5s (samples 0-2561)
# Extract ground truth for this lead
gt_signal = gt_df[test_lead].dropna().values[:len(signal_resampled)]
print(f"  Ground truth: {len(gt_signal)} samples")

# Create detailed visualization
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)

# 1. Lead image with baseline
ax1 = fig.add_subplot(gs[0, :])
ax1.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax1.axhline(y=baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax1.set_title(f'Lead {test_lead} Image with Detected Baseline', fontweight='bold', fontsize=14)
ax1.legend()
ax1.axis('off')

# 2. Extracted signal (zoomed)
ax2 = fig.add_subplot(gs[1, 0])
time_extracted = np.arange(len(signal_resampled)) / fs
num_show = min(500, len(signal_resampled))
ax2.plot(time_extracted[:num_show], signal_resampled[:num_show], 'b-', linewidth=1.5)
ax2.set_title('Extracted Signal (first 0.5s)', fontweight='bold')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Amplitude (mV)')
ax2.grid(True, alpha=0.3)

# 3. Ground truth signal (zoomed)
ax3 = fig.add_subplot(gs[1, 1])
time_gt = np.arange(len(gt_signal)) / fs
num_show_gt = min(500, len(gt_signal))
ax3.plot(time_gt[:num_show_gt], gt_signal[:num_show_gt], 'r-', linewidth=1.5)
ax3.set_title('Ground Truth Signal (first 0.5s)', fontweight='bold')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Amplitude (mV)')
ax3.grid(True, alpha=0.3)

# 4. Overlay comparison (zoomed)
ax4 = fig.add_subplot(gs[2, :])
ax4.plot(time_extracted[:num_show], signal_resampled[:num_show], 'b-', linewidth=1.5, label='Extracted', alpha=0.7)
ax4.plot(time_gt[:num_show_gt], gt_signal[:num_show_gt], 'r--', linewidth=1.5, label='Ground Truth', alpha=0.7)
ax4.set_title('Overlay Comparison (first 0.5s)', fontweight='bold', fontsize=14)
ax4.set_xlabel('Time (s)')
ax4.set_ylabel('Amplitude (mV)')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5. Full signals comparison
ax5 = fig.add_subplot(gs[3, :])
ax5.plot(time_extracted, signal_resampled, 'b-', linewidth=0.8, label='Extracted', alpha=0.7)
ax5.plot(time_gt, gt_signal, 'r--', linewidth=0.8, label='Ground Truth', alpha=0.7)
ax5.set_title('Full Signal Comparison', fontweight='bold', fontsize=14)
ax5.set_xlabel('Time (s)')
ax5.set_ylabel('Amplitude (mV)')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Statistics
min_len = min(len(signal_resampled), len(gt_signal))
correlation = np.corrcoef(signal_resampled[:min_len], gt_signal[:min_len])[0, 1]
rmse = np.sqrt(np.mean((signal_resampled[:min_len] - gt_signal[:min_len]) ** 2))

fig.suptitle(f'Lead {test_lead} Extraction Analysis | Corr={correlation:.3f}, RMSE={rmse:.4f} mV',
             fontsize=16, fontweight='bold')

plt.savefig('outputs/extraction_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print(f"\nSaved: outputs/extraction_analysis.png")
print(f"\nMetrics:")
print(f"  Correlation: {correlation:.3f}")
print(f"  RMSE: {rmse:.4f} mV")
print(f"  Extracted range: [{signal_resampled.min():.3f}, {signal_resampled.max():.3f}] mV")
print(f"  GT range: [{gt_signal.min():.3f}, {gt_signal.max():.3f}] mV")
