#!/usr/bin/env python3
"""
Debug grid corner detection to see why corners aren't aligned
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_perspective_correction import find_grid_intersections

# Test on one image
img_path = Path("data/train/1006427285/1006427285-0005.png")

img_original = cv2.imread(str(img_path))
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

h_lines = np.array(sorted(grid_result['h_lines']))
v_lines = np.array(sorted(grid_result['v_lines']))

print("="*80)
print("GRID LINE ANALYSIS")
print("="*80)

margin = 1

print(f"\nTotal H-lines: {len(h_lines)}")
print(f"Total V-lines: {len(v_lines)}")

print(f"\nSelected H-lines (margin={margin}):")
print(f"  Top:    h_lines[{margin}] = {h_lines[margin]:.1f}")
print(f"  Bottom: h_lines[-{margin+1}] = {h_lines[-(margin+1)]:.1f}")

print(f"\nSelected V-lines (margin={margin}):")
print(f"  Left:  v_lines[{margin}] = {v_lines[margin]:.1f}")
print(f"  Right: v_lines[-{margin+1}] = {v_lines[-(margin+1)]:.1f}")

print(f"\nH-lines near selected bottom line:")
for i in range(max(0, len(h_lines)-(margin+5)), len(h_lines)):
    idx = i - len(h_lines)  # Negative index
    print(f"  h_lines[{idx:3d}] = {h_lines[i]:.1f}")

print(f"\nV-lines near selected right line:")
for i in range(max(0, len(v_lines)-(margin+5)), len(v_lines)):
    idx = i - len(v_lines)  # Negative index
    print(f"  v_lines[{idx:3d}] = {v_lines[i]:.1f}")

# Calculate intersections
tl, tr, bl, br = find_grid_intersections(h_lines, v_lines, margin=margin)

print(f"\nCalculated corner intersections:")
print(f"  TL: {tl}")
print(f"  TR: {tr}")
print(f"  BL: {bl}")
print(f"  BR: {br}")

print(f"\nAlignment check:")
print(f"  Top row:    TL.y={tl[1]:.1f}, TR.y={tr[1]:.1f}, diff={abs(tl[1]-tr[1]):.1f}")
print(f"  Bottom row: BL.y={bl[1]:.1f}, BR.y={br[1]:.1f}, diff={abs(bl[1]-br[1]):.1f}")
print(f"  Left col:   TL.x={tl[0]:.1f}, BL.x={bl[0]:.1f}, diff={abs(tl[0]-bl[0]):.1f}")
print(f"  Right col:  TR.x={tr[0]:.1f}, BR.x={br[0]:.1f}, diff={abs(tr[0]-br[0]):.1f}")

# Check actual grid spacing
h_spacing = np.median(np.diff(h_lines))
v_spacing = np.median(np.diff(v_lines))

print(f"\nMedian grid spacing:")
print(f"  Horizontal: {h_spacing:.1f} pixels")
print(f"  Vertical:   {v_spacing:.1f} pixels")

print("\n" + "="*80)
