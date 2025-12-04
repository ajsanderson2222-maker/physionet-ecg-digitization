#!/usr/bin/env python3
"""
Compare the two extraction methods to see what's different
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min
from calibration_pulse_detector import extract_baseline_from_pulse

# Load and process image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Extract Lead I from row 0
row_0 = rows[0]
px_per_mm = grid_result['pixels_per_mm']
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]  # Lead I

lead_image = lead_i['image']
baseline_y = extract_baseline_from_pulse(lead_image)

print(f"Lead I image: {lead_image.shape}")
print(f"Baseline Y: {baseline_y:.1f}")

# Method 1: EXACT method from lead_splitting_analysis.py
signal_method1 = extract_signal_column_min(lead_image, baseline_y)
print(f"\nMethod 1 (lead_splitting style):")
print(f"  Length: {len(signal_method1)} pixels")
print(f"  Range: [{signal_method1.min():.1f}, {signal_method1.max():.1f}] pixels")

# Method 2: What compare_extracted_vs_gt.py does
signal_method2 = extract_signal_column_min(lead_image, baseline_y)
cal_pulse_width = int(5 * px_per_mm)  # 40 pixels
signal_method2_cropped = signal_method2[cal_pulse_width:]
print(f"\nMethod 2 (compare script):")
print(f"  Original length: {len(signal_method2)} pixels")
print(f"  After crop: {len(signal_method2_cropped)} pixels")
print(f"  Range: [{signal_method2_cropped.min():.1f}, {signal_method2_cropped.max():.1f}] pixels")

# Create comparison plot
fig, axes = plt.subplots(3, 1, figsize=(16, 12))

# 1. Lead image
ax = axes[0]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax.axvline(40, color='yellow', linewidth=2, linestyle=':', label='Cal pulse end (40px)')
ax.set_title(f'Lead I Image ({lead_image.shape[1]}px wide)', fontweight='bold', fontsize=14)
ax.legend()
ax.set_xlabel('X (pixels)')

# 2. Method 1 - Full signal (like lead_splitting)
ax = axes[1]
ax.plot(signal_method1, 'b-', linewidth=1)
ax.axhline(0, color='red', linewidth=1, linestyle='--', label='Baseline')
ax.axvline(40, color='yellow', linewidth=2, linestyle=':', label='Cal pulse end')
ax.set_title('Method 1: Full Signal (lead_splitting style)', fontweight='bold', fontsize=12)
ax.set_xlabel('X (pixels)')
ax.set_ylabel('Amplitude (pixels from baseline)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 480)

# 3. Overlay comparison
ax = axes[2]
ax.plot(signal_method1, 'b-', linewidth=1, alpha=0.7, label='Method 1 (full)')
# Shift method 2 to align
x_shifted = np.arange(40, 40 + len(signal_method2_cropped))
ax.plot(x_shifted, signal_method2_cropped, 'r--', linewidth=1, alpha=0.7, label='Method 2 (cropped, shifted back)')
ax.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.3)
ax.axvline(40, color='yellow', linewidth=2, linestyle=':', label='Cal pulse end')
ax.set_title('Overlay: Both Methods (pixels)', fontweight='bold', fontsize=12)
ax.set_xlabel('X (pixels)')
ax.set_ylabel('Amplitude (pixels from baseline)')
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_xlim(0, 480)

plt.tight_layout()
plt.savefig('outputs/extraction_method_comparison.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/extraction_method_comparison.png")

# Check if they're identical in the overlapping region
overlap_start = 40
overlap_signal1 = signal_method1[overlap_start:]
overlap_signal2 = signal_method2_cropped

if len(overlap_signal1) == len(overlap_signal2):
    diff = np.abs(overlap_signal1 - overlap_signal2)
    print(f"\nDifference between methods in overlapping region:")
    print(f"  Max difference: {diff.max():.6f} pixels")
    print(f"  Mean difference: {diff.mean():.6f} pixels")
    if diff.max() < 0.001:
        print("  Methods are IDENTICAL!")
    else:
        print("  Methods are DIFFERENT!")

# Now show what resampling does
from signal_extractor import resample_signal

# Convert to mV
px_per_mv = px_per_mm * 10  # 80 pixels per mV
signal_mv = signal_method2_cropped / px_per_mv

# Resample to 2562
signal_resampled = resample_signal(signal_mv, 2562)

print(f"\nAfter resampling:")
print(f"  Original: {len(signal_mv)} values")
print(f"  Resampled: {len(signal_resampled)} values")
print(f"  Stretched by factor: {len(signal_resampled) / len(signal_mv):.3f}")

# Create additional plot showing resampling effect
fig2, axes2 = plt.subplots(2, 1, figsize=(16, 8))

# Before resampling (in pixels)
ax = axes2[0]
ax.plot(signal_method2_cropped, 'b-', linewidth=1)
ax.set_title(f'Before Resampling: {len(signal_method2_cropped)} pixels', fontweight='bold', fontsize=12)
ax.set_xlabel('Pixel index')
ax.set_ylabel('Amplitude (pixels)')
ax.grid(True, alpha=0.3)

# After resampling (in mV)
ax = axes2[1]
ax.plot(signal_resampled, 'r-', linewidth=1)
ax.set_title(f'After Resampling: {len(signal_resampled)} samples (stretched {len(signal_resampled)/len(signal_mv):.2f}x)',
             fontweight='bold', fontsize=12)
ax.set_xlabel('Sample index')
ax.set_ylabel('Amplitude (mV)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/resampling_effect.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/resampling_effect.png")
