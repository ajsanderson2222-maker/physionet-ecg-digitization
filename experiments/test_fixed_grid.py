#!/usr/bin/env python3
"""
Test fixed grid detector
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_detector_fixed import detect_grid_consistent
from grid_perspective_correction import apply_grid_correction_to_pipeline

print("="*80)
print("TESTING FIXED GRID DETECTOR")
print("="*80)

# Load test image
test_record = "1457768453"
img_path = f"data/train/{test_record}/{test_record}-0001.png"
img_original = cv2.imread(img_path)

# Preprocess
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

print("\n[1] OLD GRID DETECTOR (detect_grid_robust_improved)")
print("-"*80)
grid_old = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=True)

print("\n[2] FIXED GRID DETECTOR (detect_grid_consistent)")
print("-"*80)
grid_new = detect_grid_consistent(img_preprocessed, debug=True)

print("\n" + "="*80)
print("COMPARISON")
print("="*80)

print(f"\nOLD detector:")
print(f"  H lines: {len(grid_old.get('h_lines', []))} lines, spacing: {grid_old.get('h_spacing', 0):.2f} px")
print(f"  V lines: {len(grid_old.get('v_lines', []))} lines, spacing: {grid_old.get('v_spacing', 0):.2f} px")
print(f"  Calibration: {grid_old.get('mv_to_pixel', 0):.1f} px/mV")

if grid_old.get('h_spacing', 0) > 0 and grid_old.get('v_spacing', 0) > 0:
    old_h_mm = grid_old['h_spacing']
    old_v_mm = grid_old['v_spacing']
    # Apply the heuristic from old detector
    if old_h_mm > 15:
        old_h_mm = old_h_mm / 5.0
    if old_v_mm > 15:
        old_v_mm = old_v_mm / 5.0
    print(f"  Interpreted as: H={old_h_mm:.2f} px/mm, V={old_v_mm:.2f} px/mm")

print(f"\nNEW detector:")
print(f"  H lines: {len(grid_new.get('h_lines', []))} lines, spacing: {grid_new.get('h_spacing', 0):.2f} px")
print(f"  V lines: {len(grid_new.get('v_lines', []))} lines, spacing: {grid_new.get('v_spacing', 0):.2f} px")
print(f"  Calibration: {grid_new.get('mv_to_pixel', 0):.1f} px/mV")
print(f"  Direct: {grid_new['h_spacing']:.2f} px/mm horizontal, {grid_new['v_spacing']:.2f} px/mm vertical")

# Check if consistent
if grid_new.get('h_spacing', 0) > 0 and grid_new.get('v_spacing', 0) > 0:
    ratio = max(grid_new['h_spacing'], grid_new['v_spacing']) / min(grid_new['h_spacing'], grid_new['v_spacing'])
    print(f"  H/V ratio: {ratio:.3f} {'✓ CONSISTENT' if ratio < 1.3 else '⚠ INCONSISTENT'}")

# Apply perspective correction with new grid
print("\n[3] APPLYING PERSPECTIVE CORRECTION WITH NEW GRID")
print("-"*80)

corrected_preprocessed, corrected_original, updated_grid = \
    apply_grid_correction_to_pipeline(
        img_preprocessed, img_original, grid_new,
        margin=1, debug=False
    )

print(f"Corrected image: {corrected_original.shape[1]}×{corrected_original.shape[0]}")
print(f"Updated grid:")
print(f"  H lines: {len(updated_grid.get('h_lines', []))}, spacing: {updated_grid.get('h_spacing', 0):.2f} px")
print(f"  V lines: {len(updated_grid.get('v_lines', []))}, spacing: {updated_grid.get('v_spacing', 0):.2f} px")
print(f"  Calibration: {updated_grid.get('mv_to_pixel', 0):.1f} px/mV")

print("\n" + "="*80)
print("SUCCESS" if ratio < 1.3 else "NEEDS ADJUSTMENT")
print("="*80)
