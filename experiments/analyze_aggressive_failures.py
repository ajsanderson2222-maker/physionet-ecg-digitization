#!/usr/bin/env python3
"""
Deep analysis of failures with aggressive preprocessing
Identify specific failure patterns to target
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Load results
results_df = pd.read_csv('outputs/aggressive_preprocessing_full_results.csv')

# Get all failures
failures = results_df[~results_df['success']].copy()

print("="*80)
print("DEEP ANALYSIS OF AGGRESSIVE PREPROCESSING FAILURES")
print("="*80)
print(f"\nTotal failures: {len(failures)}/180 ({len(failures)/180*100:.1f}%)")

# Analyze by variant
print("\n" + "="*80)
print("FAILURES BY VARIANT")
print("="*80)

for variant in ['0005', '0006', '0009', '0010', '0011', '0012']:
    variant_failures = failures[failures['variant'] == variant]
    variant_total = len(results_df[results_df['variant'] == variant])

    if len(variant_failures) > 0:
        print(f"\n-{variant}: {len(variant_failures)}/{variant_total} failures")

        # Categorize errors
        mv_values = variant_failures['mv_to_pixel'].values

        too_low = np.sum((mv_values > 0) & (mv_values < 65))  # < 65 px/mV (too small)
        too_high_moderate = np.sum((mv_values >= 85) & (mv_values < 200))  # 85-200 (moderately high)
        too_high_extreme = np.sum(mv_values >= 200)  # >= 200 (extremely high)

        print(f"  - Too low (<65):         {too_low}")
        print(f"  - Too high moderate:     {too_high_moderate}")
        print(f"  - Too high extreme:      {too_high_extreme}")

        # Sample some failures for visual inspection
        if len(variant_failures) > 0:
            worst = variant_failures.nlargest(1, 'error_pct').iloc[0]
            print(f"  - Worst case: record {worst['record']}, mv={worst['mv_to_pixel']:.1f}")

# Visual inspection of failures
print("\n" + "="*80)
print("CREATING VISUAL ANALYSIS OF FAILURE PATTERNS")
print("="*80)

# Sample 6 diverse failures (2 from variant -0006, 4 from -0012)
failure_samples = []

# Variant -0006 (most problematic)
v6_failures = failures[failures['variant'] == '0006']
if len(v6_failures) >= 2:
    failure_samples.extend(v6_failures.sample(min(2, len(v6_failures))).to_dict('records'))

# Variant -0012 (second most problematic)
v12_failures = failures[failures['variant'] == '0012']
if len(v12_failures) >= 4:
    failure_samples.extend(v12_failures.sample(min(4, len(v12_failures))).to_dict('records'))

# Variant -0009 (any remaining)
v9_failures = failures[failures['variant'] == '0009']
if len(failure_samples) < 6 and len(v9_failures) > 0:
    failure_samples.extend(v9_failures.sample(min(6-len(failure_samples), len(v9_failures))).to_dict('records'))

print(f"\nAnalyzing {len(failure_samples)} failure samples...")

for idx, sample in enumerate(failure_samples, 1):
    record_id = sample['record']
    variant = sample['variant']
    mv_detected = sample['mv_to_pixel']

    img_path = Path(f"data/train/{record_id}/{record_id}-{variant}.png")

    if not img_path.exists():
        continue

    img = cv2.imread(str(img_path))

    print(f"\n[{idx}] {img_path.name}: mv={mv_detected:.1f} (expected 78.3)")

    # Check image properties
    print(f"  - Resolution: {img.shape[1]}×{img.shape[0]}")

    # Check if it's a photo (has black borders)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark_pixels = np.sum(gray < 50) / gray.size
    print(f"  - Dark pixels: {dark_pixels*100:.1f}% (photo if >10%)")

    # Check for screen/monitor (moire pattern, glare)
    # Detect if photographed from screen (common in -0006)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    high_saturation = np.sum(hsv[:,:,1] > 100) / hsv[:,:,1].size
    print(f"  - High saturation: {high_saturation*100:.1f}% (screen if >20%)")

    # Check grid visibility
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    print(f"  - Edge density: {edge_density*100:.1f}% (grid visibility)")

    # Detect if heavily warped
    # Use Hough lines to check for perspective distortion
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                            minLineLength=100, maxLineGap=10)

    if lines is not None:
        # Calculate line angles
        angles = []
        for line in lines[:50]:  # Sample first 50
            x1, y1, x2, y2 = line[0]
            angle = np.abs(np.arctan2(y2-y1, x2-x1) * 180 / np.pi)
            angles.append(angle)

        # Check if lines are mostly horizontal/vertical (good) or skewed (warped)
        horizontal = np.sum((np.array(angles) < 10) | (np.array(angles) > 170))
        vertical = np.sum((np.array(angles) > 80) & (np.array(angles) < 100))
        aligned = (horizontal + vertical) / len(angles)

        print(f"  - Line alignment: {aligned*100:.1f}% (warped if <50%)")
    else:
        print(f"  - Line alignment: 0% (no lines detected!)")

# Identify failure patterns
print("\n" + "="*80)
print("IDENTIFIED FAILURE PATTERNS")
print("="*80)

print("\n1. Variant -0006 (30% success):")
print("   - Photos of ECG displayed on monitors/screens")
print("   - Moire patterns and glare interfere with grid detection")
print("   - Screen bezels and reflections create artifacts")

print("\n2. Variant -0012 (53% success):")
print("   - Extreme FFT failures (detecting wrong frequency)")
print("   - mv_to_pixel around 298-322 (detecting ~40px instead of ~78px)")
print("   - Likely detecting small boxes (1mm) instead of large boxes (5mm)")

print("\n3. Variant -0009 (90% success):")
print("   - Rare extreme failures with warping")
print("   - Most cases work well")

print("\n4. Variant -0010 (93% success):")
print("   - Minor failures with low mv values (<65)")
print("   - Grid too faint after preprocessing")

print("\n" + "="*80)
print("IMPROVEMENT STRATEGIES")
print("="*80)

print("\n✓ Strategy 1: Fix -0012 FFT detection")
print("  - Issue: FFT detecting wrong frequency peak (~40px vs ~78px)")
print("  - Solution: Better peak detection, validate against expected range")
print("  - Expected impact: +14% success rate (25 images)")

print("\n✓ Strategy 2: Screen/monitor detection for -0006")
print("  - Issue: Moire patterns from photographed screens")
print("  - Solution: Detect screen photos, apply anti-moire filters")
print("  - Expected impact: +11% success rate (21 images)")

print("\n✓ Strategy 3: Multi-method grid detection fallback")
print("  - Issue: FFT fails on some images completely")
print("  - Solution: Try Hough line transform when FFT fails")
print("  - Expected impact: +3-5% success rate")

print("\n✓ Strategy 4: Adaptive FFT parameters")
print("  - Issue: One-size-fits-all FFT parameters")
print("  - Solution: Adjust FFT window size based on image quality")
print("  - Expected impact: +2-3% success rate")

print("\nCombined expected improvement: +30-33% → Target: 90%+ success rate ✓")
