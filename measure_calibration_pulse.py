#!/usr/bin/env python3
"""
Measure calibration pulse dimensions to derive px/mm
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
from signal_extractor import find_baseline

# Load and process image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

print("=" * 70)
print("CALIBRATION PULSE MEASUREMENTS")
print("=" * 70)
print("Expected dimensions:")
print("  Width:  200ms at 25mm/s = 5mm")
print("  Height: 1mV = 10mm")
print()

# Extract row image (before lead splitting)
row_0 = rows[0]
row_image = img[row_0['y_start']:row_0['y_end'], row_0['x_start']:row_0['x_end']]

print(f"Row image: {row_image.shape}")
print()

all_pulse_widths = []
all_pulse_heights = []

# Look at 4 calibration pulse regions
# Based on layout: 10mm margin, then cal pulse, then lead sections
px_per_mm_approx = 7.857
left_margin = int(10 * px_per_mm_approx)  # ~78px
lead_width = 480  # pixels per lead

# Each lead has a cal pulse at its start
for lead_idx in range(4):
    # Calculate where this lead's cal pulse should be
    # Left margin + lead_idx * lead_width
    lead_start_x = left_margin + lead_idx * lead_width

    # Extract region around the calibration pulse
    # Look from lead_start to lead_start + 80 (should contain the 5mm = ~40px pulse)
    pulse_region_start = lead_start_x
    pulse_region_end = lead_start_x + 80

    if pulse_region_end > row_image.shape[1]:
        continue

    lead_image = row_image[:, pulse_region_start:pulse_region_end]

    # Convert to grayscale if needed
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Find baseline
    baseline_y = find_baseline(lead_image)

    # Look for calibration pulse in the leftmost region (first 100 pixels)
    search_region = 100

    # Extract trace in this region
    trace_y = []
    for col in range(min(search_region, width)):
        if len(lead_image.shape) == 3:
            column_bgr = lead_image[:, col, :]
            b = column_bgr[:, 0]
            g = column_bgr[:, 1]
            r = column_bgr[:, 2]
            black_mask = (r < 80) & (g < 80) & (b < 80)
        else:
            column = gray[:, col]
            black_mask = column < 120

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]
            trace_y.append(np.median(black_positions))
        else:
            trace_y.append(np.nan)

    trace_y = np.array(trace_y)

    # Fill NaN
    valid = ~np.isnan(trace_y)
    if np.sum(valid) < 2:
        continue

    trace_y[~valid] = np.interp(
        np.where(~valid)[0],
        np.where(valid)[0],
        trace_y[valid]
    )

    # Convert to amplitude relative to baseline
    amplitude = baseline_y - trace_y

    # Look for the calibration pulse: a rectangular pulse
    # It should have sustained high amplitude for a duration

    # Smooth slightly to reduce noise
    from scipy.ndimage import gaussian_filter1d
    amplitude_smooth = gaussian_filter1d(amplitude, sigma=1.5)

    # Threshold: pulse is where amplitude > 50% of max
    threshold = np.max(amplitude_smooth) * 0.5
    pulse_region = amplitude_smooth > threshold

    if np.any(pulse_region):
        # Find continuous pulse region
        pulse_start = None
        pulse_end = None

        for i in range(len(pulse_region)):
            if pulse_region[i] and pulse_start is None:
                pulse_start = i
            elif not pulse_region[i] and pulse_start is not None and pulse_end is None:
                pulse_end = i
                break

        if pulse_start is not None and pulse_end is None:
            pulse_end = len(pulse_region) - 1

        if pulse_start is not None and pulse_end is not None:
            # Measure pulse width
            pulse_width_px = pulse_end - pulse_start

            # Measure pulse height (max amplitude in pulse region)
            pulse_height_px = np.max(amplitude_smooth[pulse_start:pulse_end])

            # Only accept reasonable pulses (not too small, not too large)
            if 20 < pulse_width_px < 80 and pulse_height_px > 30:
                all_pulse_widths.append(pulse_width_px)
                all_pulse_heights.append(pulse_height_px)

                lead_names = ['I', 'II', 'III', 'aVR']
                print(f"Lead {lead_idx} ({lead_names[lead_idx]}):")
                print(f"  Pulse region: x={pulse_start} to x={pulse_end} (relative to extracted region)")
                print(f"  Width:  {pulse_width_px:.1f} pixels")
                print(f"  Height: {pulse_height_px:.1f} pixels")

                # Calculate implied px/mm
                # Width: 5mm → px/mm = width_px / 5
                # Height: 10mm → px/mm = height_px / 10
                px_per_mm_from_width = pulse_width_px / 5.0
                px_per_mm_from_height = pulse_height_px / 10.0

                print(f"  → Width  implies: {px_per_mm_from_width:.6f} px/mm (horizontal)")
                print(f"  → Height implies: {px_per_mm_from_height:.6f} px/mm (vertical)")
                print()

# Summary statistics
if len(all_pulse_widths) > 0:
    print("=" * 70)
    print("SUMMARY ACROSS ALL CALIBRATION PULSES")
    print("=" * 70)

    widths = np.array(all_pulse_widths)
    heights = np.array(all_pulse_heights)

    print(f"Measured {len(widths)} calibration pulses\n")

    print("PULSE WIDTH (horizontal timing):")
    print(f"  Median: {np.median(widths):.3f} pixels")
    print(f"  Mean:   {np.mean(widths):.3f} ± {np.std(widths):.3f}")
    print(f"  Range:  [{np.min(widths):.1f}, {np.max(widths):.1f}]")

    px_per_mm_widths = widths / 5.0  # 5mm expected width
    print(f"  → Horizontal px/mm: {np.median(px_per_mm_widths):.6f} (median)")
    print(f"                      {np.mean(px_per_mm_widths):.6f} (mean)")
    print()

    print("PULSE HEIGHT (vertical amplitude):")
    print(f"  Median: {np.median(heights):.3f} pixels")
    print(f"  Mean:   {np.mean(heights):.3f} ± {np.std(heights):.3f}")
    print(f"  Range:  [{np.min(heights):.1f}, {np.max(heights):.1f}]")

    px_per_mm_heights = heights / 10.0  # 10mm expected height (1mV)
    print(f"  → Vertical px/mm: {np.median(px_per_mm_heights):.6f} (median)")
    print(f"                    {np.mean(px_per_mm_heights):.6f} (mean)")
    print()

    print("=" * 70)
    print("COMPARISON:")
    print(f"  Theoretical (2200/280):      7.857143 px/mm")
    print(f"  Grid measurement:            7.874000 px/mm")
    print(f"  Cal pulse (horizontal):      {np.median(px_per_mm_widths):.6f} px/mm")
    print(f"  Cal pulse (vertical):        {np.median(px_per_mm_heights):.6f} px/mm")
    print(f"  Optimal from correlation:    7.895000 px/mm")
    print("=" * 70)

    # Visualize one example pulse (first calibration pulse)
    pulse_region_start = left_margin
    pulse_region_end = left_margin + 80
    lead_image = row_image[:, pulse_region_start:pulse_region_end]
    baseline_y = find_baseline(lead_image)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Top: show the lead image with pulse region
    ax = axes[0]
    ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
    ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')
    ax.axvline(np.mean(widths), color='yellow', linewidth=2, linestyle='--',
               label=f'Pulse width: {np.mean(widths):.1f}px')
    ax.set_xlim(0, 150)
    ax.set_title('Calibration Pulse Region (Lead I)', fontweight='bold', fontsize=14)
    ax.legend()
    ax.set_xlabel('X (pixels)')

    # Bottom: extracted amplitude trace
    gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    trace_y = []
    for col in range(min(150, lead_image.shape[1])):
        column_bgr = lead_image[:, col, :]
        b = column_bgr[:, 0]
        g = column_bgr[:, 1]
        r = column_bgr[:, 2]
        black_mask = (r < 80) & (g < 80) & (b < 80)

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]
            trace_y.append(np.median(black_positions))
        else:
            trace_y.append(np.nan)

    trace_y = np.array(trace_y)
    valid = ~np.isnan(trace_y)
    if np.sum(valid) >= 2:
        trace_y[~valid] = np.interp(np.where(~valid)[0], np.where(valid)[0], trace_y[valid])

    amplitude = baseline_y - trace_y

    ax = axes[1]
    ax.plot(amplitude, 'b-', linewidth=2, label='Amplitude from baseline')
    ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.5)
    ax.axhline(np.median(heights), color='green', linewidth=2, linestyle='--',
               label=f'Pulse height: {np.median(heights):.1f}px')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Amplitude (pixels)')
    ax.set_title('Extracted Amplitude Trace', fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlim(0, 150)

    plt.tight_layout()
    plt.savefig('outputs/calibration_pulse_measurement.png', dpi=150, bbox_inches='tight')
    print("\nSaved: outputs/calibration_pulse_measurement.png")

else:
    print("No valid calibration pulses detected!")
