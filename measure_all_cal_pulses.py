#!/usr/bin/env python3
"""
Measure all calibration pulses across the ECG
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from scipy.ndimage import gaussian_filter1d

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

print("=" * 70)
print("MEASURE ALL CALIBRATION PULSES")
print("=" * 70)

all_widths = []
all_heights = []

# Process each row
for row_idx, row in enumerate(rows):
    if row['is_rhythm_strip']:
        continue  # Skip rhythm strip

    row_image = img[row['y_start']:row['y_end'], row['x_start']:row['x_end']]
    row_width = row_image.shape[1]

    # Approximate positions of calibration pulses
    # 10mm margin ~= 78px, then each lead is ~480px
    px_per_mm_approx = 7.857
    left_margin = int(10 * px_per_mm_approx)
    lead_spacing = 480

    for lead_idx in range(4):  # 4 leads per row
        # Extract region around cal pulse
        pulse_x_start = left_margin + lead_idx * lead_spacing - 10  # 10px margin
        pulse_x_end = pulse_x_start + 80  # 80px window

        if pulse_x_end > row_width:
            continue

        pulse_region = row_image[:, pulse_x_start:pulse_x_end]

        # Extract trace
        trace_y = []
        for col in range(pulse_region.shape[1]):
            column_bgr = pulse_region[:, col, :]
            b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]
            black_mask = (r < 80) & (g < 80) & (b < 80)

            if np.any(black_mask):
                trace_y.append(np.median(np.where(black_mask)[0]))
            else:
                trace_y.append(np.nan)

        trace_y = np.array(trace_y)
        valid = ~np.isnan(trace_y)

        if np.sum(valid) < 10:
            continue

        trace_y[~valid] = np.interp(
            np.where(~valid)[0],
            np.where(valid)[0],
            trace_y[valid]
        )

        # Baseline and amplitude
        baseline = np.median(trace_y)
        amplitude = baseline - trace_y
        amplitude_smooth = gaussian_filter1d(amplitude, sigma=1.5)

        # Find pulse region
        max_amp = np.max(amplitude_smooth)
        threshold = max_amp * 0.7

        high = amplitude_smooth > threshold

        # Find continuous regions
        regions = []
        in_region = False
        start = None

        for i in range(len(high)):
            if high[i] and not in_region:
                in_region = True
                start = i
            elif not high[i] and in_region:
                in_region = False
                regions.append((start, i-1))

        if in_region:
            regions.append((start, len(high)-1))

        if len(regions) > 0:
            # Take widest region
            widths = [(end - start + 1) for start, end in regions]
            pulse_idx = np.argmax(widths)
            pulse_start, pulse_end = regions[pulse_idx]

            width_px = pulse_end - pulse_start + 1
            height_px = np.max(amplitude_smooth[pulse_start:pulse_end+1])

            lead_name = row['lead_names'][lead_idx] if lead_idx < len(row['lead_names']) else f"Lead{lead_idx}"

            # Filter reasonable pulses
            if 25 < width_px < 60 and height_px > 50:
                all_widths.append(width_px)
                all_heights.append(height_px)
                print(f"Row {row_idx}, {lead_name:4s}: width={width_px:2d}px, height={height_px:5.1f}px  ✓")
            else:
                print(f"Row {row_idx}, {lead_name:4s}: width={width_px:2d}px, height={height_px:5.1f}px  [FILTERED]")

# Summary
print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

if len(all_widths) > 0:
    widths = np.array(all_widths)
    heights = np.array(all_heights)

    print(f"Measured {len(widths)} calibration pulses\n")

    print("WIDTHS (horizontal, 5mm expected):")
    print(f"  Median: {np.median(widths):.1f} px → {np.median(widths)/5:.6f} px/mm")
    print(f"  Mean:   {np.mean(widths):.1f} ± {np.std(widths):.1f}")
    print(f"  Range:  [{np.min(widths)}, {np.max(widths)}]")
    print()

    print("HEIGHTS (vertical, 10mm expected):")
    print(f"  Median: {np.median(heights):.1f} px → {np.median(heights)/10:.6f} px/mm")
    print(f"  Mean:   {np.mean(heights):.1f} ± {np.std(heights):.1f}")
    print(f"  Range:  [{np.min(heights):.1f}, {np.max(heights):.1f}]")
    print()

    # Check if widths vary across position (left to right)
    print("Analyzing variation:")
    print(f"  Width std dev: {np.std(widths):.2f} px ({np.std(widths)/np.mean(widths)*100:.1f}%)")
    print(f"  Height std dev: {np.std(heights):.2f} px ({np.std(heights)/np.mean(heights)*100:.1f}%)")
    print()

    px_per_mm_h = np.median(widths) / 5.0
    px_per_mm_v = np.median(heights) / 10.0

    print("=" * 70)
    print("FINAL COMPARISON:")
    print(f"  Theoretical (2200/280):      7.857143 px/mm")
    print(f"  Grid measurement (5mm box):  7.874000 px/mm")
    print(f"  Cal pulse horizontal (5mm):  {px_per_mm_h:.6f} px/mm")
    print(f"  Cal pulse vertical (10mm):   {px_per_mm_v:.6f} px/mm")
    print(f"  Optimal from correlation:    7.895000 px/mm")
    print("=" * 70)

    # Is cal pulse width closer to 39px (from grid)?
    if abs(np.median(widths) - 39) < 2:
        print("\nNOTE: Pulse width is close to 39px (5mm from grid measurement)")
        print(f"      39px / 5mm = 7.8 px/mm")
else:
    print("No valid calibration pulses detected!")
