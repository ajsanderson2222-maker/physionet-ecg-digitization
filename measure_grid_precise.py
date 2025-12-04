#!/usr/bin/env python3
"""
Precise grid measurement using longer distances
"""

import cv2
import numpy as np

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')

# Isolate red grid
b, g, r = cv2.split(img)
red_mask = (r > 100) & (g < 80) & (b < 80)
grid_only = np.zeros_like(r, dtype=np.uint8)
grid_only[red_mask] = 255

height, width = grid_only.shape
print(f"Image dimensions: {width}x{height} pixels\n")

# Find vertical grid lines using column sums
vertical_profile = np.sum(grid_only, axis=0)

# Smooth the profile to reduce noise
from scipy.ndimage import gaussian_filter1d
vertical_profile_smooth = gaussian_filter1d(vertical_profile, sigma=2)

# Find peaks (grid line positions)
from scipy.signal import find_peaks
peaks, _ = find_peaks(vertical_profile_smooth, distance=5, prominence=1000)

print(f"Found {len(peaks)} vertical lines")
print(f"First 10 positions: {peaks[:10]}")
print(f"Last 10 positions: {peaks[-10:]}\n")

if len(peaks) > 10:
    # Measure over different spans
    spans_mm = [10, 20, 50, 100, 200, 280]  # Different distances in mm

    print("=" * 70)
    print("MEASUREMENTS OVER DIFFERENT SPANS")
    print("=" * 70)

    for span_mm in spans_mm:
        # How many 1mm grid lines in this span?
        expected_lines = span_mm + 1  # span_mm includes both endpoints

        if len(peaks) >= expected_lines:
            # Measure multiple segments of this length
            measurements = []
            for i in range(len(peaks) - expected_lines + 1):
                pixel_span = peaks[i + expected_lines - 1] - peaks[i]
                px_per_mm = pixel_span / span_mm
                measurements.append(px_per_mm)

            measurements = np.array(measurements)
            print(f"{span_mm:3d}mm span ({expected_lines:3d} lines):")
            print(f"  Median: {np.median(measurements):.6f} px/mm")
            print(f"  Mean:   {np.mean(measurements):.6f} px/mm")
            print(f"  Std:    {np.std(measurements):.6f}")
            print(f"  Min:    {np.min(measurements):.6f} px/mm")
            print(f"  Max:    {np.max(measurements):.6f} px/mm")
            print(f"  Samples: {len(measurements)}")
        else:
            print(f"{span_mm:3d}mm span: Not enough lines detected")

    # Measure the full width
    print()
    print("=" * 70)
    print("FULL WIDTH MEASUREMENT")
    print("=" * 70)
    total_pixel_span = peaks[-1] - peaks[0]
    total_mm_span = len(peaks) - 1  # Number of 1mm intervals
    full_px_per_mm = total_pixel_span / total_mm_span
    print(f"From pixel {peaks[0]} to {peaks[-1]}")
    print(f"Pixel span: {total_pixel_span} pixels")
    print(f"MM span: {total_mm_span} mm ({len(peaks)} lines)")
    print(f"Result: {full_px_per_mm:.6f} px/mm")

    # Also check if there's variation across the image (left vs right)
    print()
    print("=" * 70)
    print("LEFT vs CENTER vs RIGHT")
    print("=" * 70)

    third = len(peaks) // 3
    left_peaks = peaks[:third]
    center_peaks = peaks[third:2*third]
    right_peaks = peaks[2*third:]

    for name, region_peaks in [("Left", left_peaks), ("Center", center_peaks), ("Right", right_peaks)]:
        if len(region_peaks) > 1:
            region_span_px = region_peaks[-1] - region_peaks[0]
            region_span_mm = len(region_peaks) - 1
            region_px_per_mm = region_span_px / region_span_mm
            print(f"{name:8s}: {region_px_per_mm:.6f} px/mm ({len(region_peaks)} lines, {region_span_mm}mm)")

# Repeat for horizontal lines
print("\n" + "=" * 70)
print("HORIZONTAL LINES")
print("=" * 70)

horizontal_profile = np.sum(grid_only, axis=1)
horizontal_profile_smooth = gaussian_filter1d(horizontal_profile, sigma=2)
peaks_h, _ = find_peaks(horizontal_profile_smooth, distance=5, prominence=1000)

print(f"Found {len(peaks_h)} horizontal lines")

if len(peaks_h) > 10:
    # Measure over 50mm span
    span_mm = 50
    expected_lines = span_mm + 1

    if len(peaks_h) >= expected_lines:
        measurements = []
        for i in range(len(peaks_h) - expected_lines + 1):
            pixel_span = peaks_h[i + expected_lines - 1] - peaks_h[i]
            px_per_mm = pixel_span / span_mm
            measurements.append(px_per_mm)

        measurements = np.array(measurements)
        print(f"50mm span: {np.median(measurements):.6f} px/mm (median)")

    # Full vertical span
    total_pixel_span = peaks_h[-1] - peaks_h[0]
    total_mm_span = len(peaks_h) - 1
    full_px_per_mm = total_pixel_span / total_mm_span
    print(f"Full height: {full_px_per_mm:.6f} px/mm ({total_mm_span}mm)")

print()
print("=" * 70)
print(f"Theoretical (2200/280):     7.857143 px/mm")
print(f"Optimal from correlation:   7.895000 px/mm")
print(f"Difference:                 0.037857 px/mm ({0.037857/7.857*100:.2f}%)")
print("=" * 70)
