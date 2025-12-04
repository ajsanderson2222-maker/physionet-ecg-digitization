#!/usr/bin/env python3
"""
Detailed diagnostic of trace pixel detection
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
from calibration_pulse_detector import crop_lead_after_pulse, extract_baseline_from_pulse

img_original = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

rows = detect_ecg_rows_by_waveform(img_original, grid_result, debug=False)
leads = split_row_into_leads(rows[1], img_original)
lead_ii = leads[0]['image']

# Get baseline from calibration pulse
baseline_from_pulse = extract_baseline_from_pulse(lead_ii)
baseline_y = baseline_from_pulse if baseline_from_pulse > 0 else lead_ii.shape[0] / 2

# Crop calibration pulse
lead_ii_cropped, pulse_offset = crop_lead_after_pulse(lead_ii, baseline_y, debug=False)

print(f"Calibration pulse offset: {pulse_offset} pixels")
print(f"Original width: {lead_ii.shape[1]}, Cropped width: {lead_ii_cropped.shape[1]}")
print(f"Baseline Y: {baseline_y}")

# Analyze a specific column with a peak
# Let's look at column 50 in the cropped image (should have part of the R-wave)
test_cols = [50, 100, 150, 200]

fig, axes = plt.subplots(len(test_cols), 3, figsize=(15, 4*len(test_cols)))

for idx, col in enumerate(test_cols):
    if col >= lead_ii_cropped.shape[1]:
        continue

    # Extract column
    column_bgr = lead_ii_cropped[:, col, :]
    b = column_bgr[:, 0]
    g = column_bgr[:, 1]
    r = column_bgr[:, 2]

    # Method 1: Grayscale threshold
    gray = cv2.cvtColor(lead_ii_cropped, cv2.COLOR_BGR2GRAY)
    gray_mask = gray[:, col] < 120

    # Method 2: Color-based (current method)
    black_mask = (r < 80) & (g < 80) & (b < 80)

    # Calculate signal position for this column
    if np.any(black_mask):
        black_positions = np.where(black_mask)[0]

        if len(black_positions) <= 5:
            # Thin trace: use median
            signal_y = np.median(black_positions)
            method = "median"
        else:
            # Thicker trace: use weighted center
            brightness = (r[black_mask] + g[black_mask] + b[black_mask]) / 3.0
            weights = 255 - brightness
            signal_y = np.average(black_positions, weights=weights)
            method = "weighted"

        amplitude_pixels = baseline_y - signal_y

        # Convert to mV
        mv_to_pixel = grid_result.get('mv_to_pixel', 47.0)
        pixels_per_mm = mv_to_pixel / 10.0
        mm_per_pixel = 1.0 / pixels_per_mm
        amplitude_mv = amplitude_pixels * mm_per_pixel * 0.1
    else:
        signal_y = baseline_y
        amplitude_pixels = 0
        amplitude_mv = 0
        method = "none"
        black_positions = []

    # Visualize column strip
    strip_width = 20
    strip_start = max(0, col - strip_width//2)
    strip_end = min(lead_ii_cropped.shape[1], col + strip_width//2)
    strip = lead_ii_cropped[:, strip_start:strip_end, :]

    # Plot 1: Strip with detected pixels highlighted
    axes[idx, 0].imshow(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
    axes[idx, 0].axvline(col - strip_start, color='yellow', linestyle='--', linewidth=2, label='Column')
    axes[idx, 0].axhline(baseline_y, color='red', linestyle='--', linewidth=1, label=f'Baseline y={baseline_y:.1f}')
    if len(black_positions) > 0:
        axes[idx, 0].axhline(signal_y, color='lime', linestyle='-', linewidth=2, label=f'Signal y={signal_y:.1f}')
    axes[idx, 0].set_title(f'Column {col} | {method} | Amp={amplitude_mv:.3f} mV', fontweight='bold')
    axes[idx, 0].legend(loc='upper right', fontsize=8)
    axes[idx, 0].set_ylabel('Y (pixels)')

    # Plot 2: Column pixel values
    axes[idx, 1].plot(r, label='Red', color='red', alpha=0.7)
    axes[idx, 1].plot(g, label='Green', color='green', alpha=0.7)
    axes[idx, 1].plot(b, label='Blue', color='blue', alpha=0.7)
    axes[idx, 1].axhline(80, color='black', linestyle=':', label='Threshold=80')
    axes[idx, 1].axvline(baseline_y, color='red', linestyle='--', alpha=0.5)
    if len(black_positions) > 0:
        axes[idx, 1].axvline(signal_y, color='lime', linestyle='-', linewidth=2)
        # Highlight detected pixels
        axes[idx, 1].axvspan(black_positions.min(), black_positions.max(), alpha=0.2, color='yellow')
    axes[idx, 1].set_xlabel('Y position (pixels)')
    axes[idx, 1].set_ylabel('Pixel value')
    axes[idx, 1].set_title(f'RGB Values | {len(black_positions)} black pixels detected')
    axes[idx, 1].legend(loc='upper right', fontsize=8)
    axes[idx, 1].grid(True, alpha=0.3)

    # Plot 3: Comparison of masks
    mask_comparison = np.zeros((gray.shape[0], 3), dtype=np.uint8)
    mask_comparison[gray_mask, 0] = 255  # Red = grayscale method
    mask_comparison[black_mask, 1] = 255  # Green = color method
    mask_comparison[gray_mask & black_mask, 2] = 255  # Blue = both

    axes[idx, 2].imshow(mask_comparison)
    axes[idx, 2].axhline(baseline_y, color='red', linestyle='--', linewidth=1)
    if len(black_positions) > 0:
        axes[idx, 2].axhline(signal_y, color='yellow', linestyle='-', linewidth=2)
    axes[idx, 2].set_title(f'Mask Comparison\nRed=Gray, Green=Color, Blue=Both')
    axes[idx, 2].set_ylabel('Y (pixels)')

    gray_count = np.sum(gray_mask)
    color_count = np.sum(black_mask)
    both_count = np.sum(gray_mask & black_mask)
    axes[idx, 2].text(0.5, 0.02, f'Gray: {gray_count} | Color: {color_count} | Both: {both_count}',
                      transform=axes[idx, 2].transAxes, fontsize=8,
                      bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('outputs/trace_pixel_detection_diagnostic.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/trace_pixel_detection_diagnostic.png")

# Also check the calibration pulse cropping in detail
print("\n" + "="*80)
print("CALIBRATION PULSE CROPPING ANALYSIS")
print("="*80)

# Look at first 200 pixels of original lead
pulse_region = lead_ii[:, :200]
print(f"Pulse region shape: {pulse_region.shape}")

# Detect calibration pulse
from calibration_pulse_detector import detect_calibration_pulse_robust
pulse_end = detect_calibration_pulse_robust(lead_ii, baseline_y, debug=True)
print(f"Detected pulse end: {pulse_end}")
print(f"After cropping, we skip: {pulse_offset} pixels")

# Visualize calibration pulse region
fig2, axes2 = plt.subplots(2, 1, figsize=(12, 6))

# Show pulse region
axes2[0].imshow(cv2.cvtColor(pulse_region, cv2.COLOR_BGR2RGB))
axes2[0].axhline(baseline_y, color='red', linestyle='--', linewidth=2, label=f'Baseline y={baseline_y:.1f}')
axes2[0].axvline(pulse_end, color='lime', linestyle='-', linewidth=2, label=f'Pulse end={pulse_end}')
axes2[0].axvline(pulse_offset, color='yellow', linestyle='--', linewidth=2, label=f'Crop offset={pulse_offset}')
axes2[0].set_title('Calibration Pulse Region', fontweight='bold')
axes2[0].legend()
axes2[0].set_ylabel('Y (pixels)')

# Show what we're keeping
keep_start = pulse_offset
keep_region = lead_ii[:, keep_start:keep_start+300]
axes2[1].imshow(cv2.cvtColor(keep_region, cv2.COLOR_BGR2RGB))
axes2[1].axhline(baseline_y, color='red', linestyle='--', linewidth=2, label=f'Baseline y={baseline_y:.1f}')
axes2[1].set_title(f'After Cropping (starting at x={keep_start})', fontweight='bold')
axes2[1].legend()
axes2[1].set_ylabel('Y (pixels)')

plt.tight_layout()
plt.savefig('outputs/calibration_pulse_diagnostic.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/calibration_pulse_diagnostic.png")
print("="*80)
