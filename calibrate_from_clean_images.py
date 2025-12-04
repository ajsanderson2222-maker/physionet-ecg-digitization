#!/usr/bin/env python3
"""
Measure true calibration factor from clean ECG images (variant -0001)
Use this as the reference for corrections on degraded images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from grid_frequency_detector_smart import detect_grid_robust_smart
from pathlib import Path
import random

print("="*80)
print("CALIBRATING FROM CLEAN IMAGES (VARIANT -0001)")
print("="*80)

# Sample records
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
sample_records = random.sample(all_records, min(50, len(all_records)))  # Use 50 clean images

print(f"\nTesting {len(sample_records)} clean images...")

calibrations = []

for record_idx, record_id in enumerate(sample_records, 1):
    img_path = Path(f"data/train/{record_id}/{record_id}-0001.png")

    if not img_path.exists():
        continue

    try:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Run smart FFT detection (no preprocessing needed for clean images)
        result = detect_grid_robust_smart(img, debug=False)
        mv_to_pixel = result['mv_to_pixel']

        # Only include reasonable values (filter outliers)
        if 70 <= mv_to_pixel <= 86:
            calibrations.append(mv_to_pixel)
            status = "✓"
        else:
            status = "✗ outlier"

        if record_idx % 10 == 0:
            print(f"[{record_idx}/{len(sample_records)}] {status} mv={mv_to_pixel:.2f}")

    except Exception as e:
        print(f"[{record_idx}] ✗ Failed: {e}")
        continue

# Calculate statistics
calibrations = np.array(calibrations)

print("\n" + "="*80)
print("CALIBRATION RESULTS FROM CLEAN IMAGES")
print("="*80)

print(f"\nValid measurements: {len(calibrations)}")
print(f"Mean:   {calibrations.mean():.3f} px/mV")
print(f"Median: {np.median(calibrations):.3f} px/mV")
print(f"Std:    {calibrations.std():.3f} px/mV")
print(f"Min:    {calibrations.min():.3f} px/mV")
print(f"Max:    {calibrations.max():.3f} px/mV")

# Calculate confidence interval
from scipy import stats
confidence_level = 0.95
confidence_interval = stats.t.interval(
    confidence_level,
    len(calibrations) - 1,
    loc=calibrations.mean(),
    scale=stats.sem(calibrations)
)

print(f"\n{int(confidence_level*100)}% Confidence Interval: [{confidence_interval[0]:.3f}, {confidence_interval[1]:.3f}]")

# Recommendation
recommended_value = np.median(calibrations)

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)
print(f"\nUse MEDIAN as reference calibration: {recommended_value:.3f} px/mV")
print(f"(Median is more robust to outliers than mean)")

print(f"\nComparison:")
print(f"  Clean image median: {recommended_value:.3f}")
print(f"  Winning solution:   78.3")
print(f"  Difference:         {abs(recommended_value - 78.3):.3f} ({abs(recommended_value - 78.3)/78.3*100:.2f}%)")

# Save calibration value
with open('CALIBRATION_VALUE.txt', 'w') as f:
    f.write(f"{recommended_value:.6f}\n")

print(f"\n✓ Saved calibration to CALIBRATION_VALUE.txt")
