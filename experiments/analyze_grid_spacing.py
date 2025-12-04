#!/usr/bin/env python3
"""
Detailed analysis of grid spacing to match optimal calibration
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')

# Work with ORIGINAL image to see the red grid
# Isolate red channel (grid lines are red)
b, g, r = cv2.split(img)

# Grid lines are red: high R, low G, low B
# Create mask for red pixels
red_mask = (r > 100) & (g < 80) & (b < 80)
grid_only = np.zeros_like(r)
grid_only[red_mask] = 255

# Also create grayscale version
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

height, width = gray.shape
print(f"Image dimensions: {width}x{height} pixels")
print(f"Theoretical: 2200/280 = {2200/280:.6f} px/mm")
print(f"Optimal from correlation: 7.895000 px/mm")
print()

# Use the grid_only mask we created earlier
binary = grid_only

# Analyze vertical lines (for horizontal spacing measurement)
print("=" * 60)
print("VERTICAL LINES (horizontal spacing)")
print("=" * 60)

# Sum along vertical axis to find vertical lines
vertical_profile = np.sum(binary, axis=0)

# Find peaks (vertical lines show as peaks in the profile)
# Use a threshold to identify line positions
threshold = np.percentile(vertical_profile, 90)
peaks = []
in_peak = False
peak_start = 0

for i in range(len(vertical_profile)):
    if vertical_profile[i] > threshold and not in_peak:
        in_peak = True
        peak_start = i
    elif vertical_profile[i] <= threshold and in_peak:
        in_peak = False
        peak_center = (peak_start + i) // 2
        peaks.append(peak_center)

peaks = np.array(peaks)
print(f"Found {len(peaks)} vertical lines")

if len(peaks) > 1:
    # Calculate spacing between consecutive lines
    spacings = np.diff(peaks)

    # Small boxes (1mm) vs large boxes (5mm)
    # Most spacings should be ~7.9 pixels (1mm) or ~39.5 pixels (5mm)
    small_box_spacings = spacings[(spacings > 5) & (spacings < 15)]
    large_box_spacings = spacings[(spacings > 30) & (spacings < 50)]

    if len(small_box_spacings) > 0:
        avg_small = np.median(small_box_spacings)
        print(f"Small box (1mm) spacing: {avg_small:.3f} pixels (median)")
        print(f"  → px/mm = {avg_small:.6f}")
        print(f"  Sample spacings: {small_box_spacings[:10]}")

    if len(large_box_spacings) > 0:
        avg_large = np.median(large_box_spacings)
        print(f"Large box (5mm) spacing: {avg_large:.3f} pixels (median)")
        print(f"  → px/mm = {avg_large/5:.6f}")
        print(f"  Sample spacings: {large_box_spacings[:10]}")

# Analyze horizontal lines (for vertical spacing measurement)
print()
print("=" * 60)
print("HORIZONTAL LINES (vertical spacing)")
print("=" * 60)

# Sum along horizontal axis to find horizontal lines
horizontal_profile = np.sum(binary, axis=1)

# Find peaks (horizontal lines)
threshold = np.percentile(horizontal_profile, 90)
peaks = []
in_peak = False
peak_start = 0

for i in range(len(horizontal_profile)):
    if horizontal_profile[i] > threshold and not in_peak:
        in_peak = True
        peak_start = i
    elif horizontal_profile[i] <= threshold and in_peak:
        in_peak = False
        peak_center = (peak_start + i) // 2
        peaks.append(peak_center)

peaks = np.array(peaks)
print(f"Found {len(peaks)} horizontal lines")

if len(peaks) > 1:
    # Calculate spacing between consecutive lines
    spacings = np.diff(peaks)

    small_box_spacings = spacings[(spacings > 5) & (spacings < 15)]
    large_box_spacings = spacings[(spacings > 30) & (spacings < 50)]

    if len(small_box_spacings) > 0:
        avg_small = np.median(small_box_spacings)
        print(f"Small box (1mm) spacing: {avg_small:.3f} pixels (median)")
        print(f"  → px/mm = {avg_small:.6f}")
        print(f"  Sample spacings: {small_box_spacings[:10]}")

    if len(large_box_spacings) > 0:
        avg_large = np.median(large_box_spacings)
        print(f"Large box (5mm) spacing: {avg_large:.3f} pixels (median)")
        print(f"  → px/mm = {avg_large/5:.6f}")
        print(f"  Sample spacings: {large_box_spacings[:10]}")

# Try more robust Hough line detection
print()
print("=" * 60)
print("HOUGH LINE DETECTION")
print("=" * 60)

# Detect lines using Hough transform
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)

if lines is not None:
    print(f"Detected {len(lines)} line segments")

    # Separate into vertical and horizontal lines
    vertical_lines = []
    horizontal_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        # Calculate angle
        if x2 - x1 == 0:
            angle = 90
        else:
            angle = abs(np.arctan((y2 - y1) / (x2 - x1)) * 180 / np.pi)

        # Vertical lines (angle close to 90)
        if angle > 85:
            vertical_lines.append((x1 + x2) / 2)
        # Horizontal lines (angle close to 0)
        elif angle < 5:
            horizontal_lines.append((y1 + y2) / 2)

    # Cluster nearby lines (lines within 5 pixels are probably the same line)
    def cluster_lines(positions, threshold=5):
        if len(positions) == 0:
            return []
        positions = sorted(positions)
        clusters = [[positions[0]]]
        for pos in positions[1:]:
            if pos - clusters[-1][-1] < threshold:
                clusters[-1].append(pos)
            else:
                clusters.append([pos])
        return [np.mean(cluster) for cluster in clusters]

    vertical_positions = cluster_lines(vertical_lines)
    horizontal_positions = cluster_lines(horizontal_lines)

    print(f"Clustered to {len(vertical_positions)} vertical lines")
    print(f"Clustered to {len(horizontal_positions)} horizontal lines")

    if len(vertical_positions) > 1:
        v_spacings = np.diff(sorted(vertical_positions))
        v_small = v_spacings[(v_spacings > 5) & (v_spacings < 15)]
        v_large = v_spacings[(v_spacings > 30) & (v_spacings < 50)]

        if len(v_small) > 0:
            print(f"Vertical lines - 1mm spacing: {np.median(v_small):.3f} px → {np.median(v_small):.6f} px/mm")
        if len(v_large) > 0:
            print(f"Vertical lines - 5mm spacing: {np.median(v_large):.3f} px → {np.median(v_large)/5:.6f} px/mm")

    if len(horizontal_positions) > 1:
        h_spacings = np.diff(sorted(horizontal_positions))
        h_small = h_spacings[(h_spacings > 5) & (h_spacings < 15)]
        h_large = h_spacings[(h_spacings > 30) & (h_spacings < 50)]

        if len(h_small) > 0:
            print(f"Horizontal lines - 1mm spacing: {np.median(h_small):.3f} px → {np.median(h_small):.6f} px/mm")
        if len(h_large) > 0:
            print(f"Horizontal lines - 5mm spacing: {np.median(h_large):.3f} px → {np.median(h_large)/5:.6f} px/mm")

# Measure in specific regions to check for distortion
print()
print("=" * 60)
print("REGIONAL MEASUREMENTS (checking for spatial variation)")
print("=" * 60)

# Divide image into left, center, right regions
regions = [
    ("Left", 0, width//3),
    ("Center", width//3, 2*width//3),
    ("Right", 2*width//3, width)
]

for region_name, x_start, x_end in regions:
    region_binary = grid_only[:, x_start:x_end]

    # Vertical profile for this region
    v_profile = np.sum(region_binary, axis=0)
    threshold = np.percentile(v_profile, 90)

    peaks = []
    in_peak = False
    peak_start = 0
    for i in range(len(v_profile)):
        if v_profile[i] > threshold and not in_peak:
            in_peak = True
            peak_start = i
        elif v_profile[i] <= threshold and in_peak:
            in_peak = False
            peaks.append((peak_start + i) // 2)

    if len(peaks) > 1:
        spacings = np.diff(peaks)
        small_spacings = spacings[(spacings > 5) & (spacings < 15)]
        if len(small_spacings) > 0:
            median_spacing = np.median(small_spacings)
            print(f"{region_name:8s}: {median_spacing:.3f} px/mm (median 1mm grid)")
