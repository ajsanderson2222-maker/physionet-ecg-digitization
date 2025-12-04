#!/usr/bin/env python3
"""
Test frequency-based grid detection on different image types
"""

import sys
sys.path.insert(0, 'src')

import cv2
from grid_frequency_detector import detect_grid_robust
import os

# Test images
test_images = [
    ("data/train/1006427285/1006427285-0001.png", "Clean Digital"),
    ("data/train/1006427285/1006427285-0003.png", "Color Scan"),
    ("data/train/1006427285/1006427285-0004.png", "B&W Scan"),
]

existing_images = [(path, name) for path, name in test_images if os.path.exists(path)]

print("="*80)
print("FREQUENCY-BASED GRID DETECTION TEST")
print("="*80)

results = []

for img_path, img_type in existing_images:
    print(f"\n{'='*80}")
    print(f"Processing: {img_type}")
    print(f"Path: {img_path}")
    print(f"{'='*80}")

    img = cv2.imread(img_path)
    result = detect_grid_robust(img, debug=True)
    results.append((img_type, result))

# Summary comparison
print("\n" + "="*80)
print("SUMMARY COMPARISON")
print("="*80)
print(f"{'Image Type':<20} {'H-lines':<10} {'V-lines':<10} {'H-spacing':<12} {'V-spacing':<12} {'mv_to_pixel':<12}")
print("-"*80)

for img_type, result in results:
    print(f"{img_type:<20} {len(result['h_lines']):<10} {len(result['v_lines']):<10} "
          f"{result['h_spacing']:<12.2f} {result['v_spacing']:<12.2f} {result['mv_to_pixel']:<12.2f}")

print("\n" + "="*80)
print("VALIDATION")
print("="*80)
print("Expected mv_to_pixel from winning solution: 78.3")

for img_type, result in results:
    diff = abs(result['mv_to_pixel'] - 78.3)
    pct_error = (diff / 78.3) * 100
    status = "✓" if pct_error < 10 else "✗"
    print(f"{status} {img_type:<20}: {result['mv_to_pixel']:.2f} (error: {pct_error:.1f}%)")

print(f"\n✓ Debug visualizations saved to: outputs/grid_fft_debug_*.png")
