#!/usr/bin/env python3
"""
Diagnose what's wrong with grid rectification
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_rectification import rectify_with_grid_detection

# Test on one problematic image
record_id = "1006427285"
img_path = Path(f"data/train/{record_id}/{record_id}-0001.png")

print("="*80)
print("DIAGNOSING GRID RECTIFICATION PROBLEM")
print("="*80)

img = cv2.imread(str(img_path))
print(f"\nOriginal image shape: {img.shape}")

# Preprocess
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
print(f"Preprocessed shape: {img_preprocessed.shape}")

# Detect grid
grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

h_lines = np.array(grid_result['h_lines'])
v_lines = np.array(grid_result['v_lines'])

print(f"\nGrid detection:")
print(f"  H lines: {len(h_lines)} detected")
print(f"  V lines: {len(v_lines)} detected")

if len(h_lines) > 0:
    print(f"  H line range: {h_lines.min():.1f} to {h_lines.max():.1f} pixels")
    print(f"  Image height: {img_preprocessed.shape[0]} pixels")
    print(f"  H coverage: {(h_lines.max() - h_lines.min()):.1f} pixels ({(h_lines.max() - h_lines.min())/img_preprocessed.shape[0]*100:.1f}%)")

if len(v_lines) > 0:
    print(f"  V line range: {v_lines.min():.1f} to {v_lines.max():.1f} pixels")
    print(f"  Image width: {img_preprocessed.shape[1]} pixels")
    print(f"  V coverage: {(v_lines.max() - v_lines.min()):.1f} pixels ({(v_lines.max() - v_lines.min())/img_preprocessed.shape[1]*100:.1f}%)")

print("\n" + "="*80)
print("PROBLEM IDENTIFIED:")
print("="*80)

if len(h_lines) > 0 and h_lines.max() < img_preprocessed.shape[0] * 0.8:
    print(f"✗ H lines only cover {(h_lines.max() - h_lines.min())/img_preprocessed.shape[0]*100:.1f}% of image height")
    print(f"✗ Bottom {img_preprocessed.shape[0] - h_lines.max():.0f} pixels have NO grid coverage")
    print(f"✗ This causes BLACK REGIONS after homography transformation")

if len(v_lines) > 0 and v_lines.max() < img_preprocessed.shape[1] * 0.8:
    print(f"✗ V lines only cover {(v_lines.max() - v_lines.min())/img_preprocessed.shape[1]*100:.1f}% of image width")
    print(f"✗ Right {img_preprocessed.shape[1] - v_lines.max():.0f} pixels have NO grid coverage")

print("\n" + "="*80)
print("SOLUTION:")
print("="*80)
print("Option A: Don't rectify at all - grid detection alone is sufficient")
print("Option B: Only rectify the region with grid coverage, keep rest as-is")
print("Option C: Extrapolate grid beyond detected region")
print("="*80)
