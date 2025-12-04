#!/usr/bin/env python3
"""
Test improved grid detector with validation, anti-moire, and Hough fallback
Target: >90% success rate for $200 tip!
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from pathlib import Path
import random
import pandas as pd

# Sample settings
NUM_RECORDS = 30  # Same 30 records for comparison
DEGRADED_VARIANTS = ["0005", "0006", "0009", "0010", "0011", "0012"]
TARGET_MV = 78.0  # Empirical calibration from clean images
ACCEPTABLE_ERROR = 10

print("="*80)
print(f"TESTING IMPROVED GRID DETECTOR - TARGET: >90% SUCCESS")
print(f"Testing {NUM_RECORDS} records × {len(DEGRADED_VARIANTS)} variants = {NUM_RECORDS * len(DEGRADED_VARIANTS)} images")
print("="*80)

# Use same random seed as before
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
sample_records = random.sample(all_records, min(NUM_RECORDS, len(all_records)))

print(f"\nTesting on {len(sample_records)} records")
print("-"*80)

results = []

for record_idx, record_id in enumerate(sample_records, 1):
    print(f"\n[{record_idx}/{len(sample_records)}] Record: {record_id}")

    for variant in DEGRADED_VARIANTS:
        img_path = Path(f"data/train/{record_id}/{record_id}-{variant}.png")

        if not img_path.exists():
            continue

        try:
            # Load image
            img = cv2.imread(str(img_path))

            if img is None:
                print(f"  -{variant}: Failed to load")
                results.append({
                    'record': record_id,
                    'variant': variant,
                    'success': False,
                    'mv_to_pixel': 0,
                    'error_pct': 999,
                    'method': 'load_failed'
                })
                continue

            # Apply aggressive preprocessing
            preprocessed = preprocess_degraded_aggressive(img, debug=False)

            # Run IMPROVED grid detection
            result = detect_grid_robust_improved(preprocessed, use_hough=True, debug=False)
            mv_to_pixel = result['mv_to_pixel']
            error_pct = abs(mv_to_pixel - TARGET_MV) / TARGET_MV * 100

            success = error_pct < ACCEPTABLE_ERROR

            status = "✓" if success else "✗"
            method = result.get('method', 'unknown')
            print(f"  -{variant}: {status} mv={mv_to_pixel:6.1f} (err={error_pct:5.1f}%) [{method}]")

            results.append({
                'record': record_id,
                'variant': variant,
                'success': success,
                'mv_to_pixel': mv_to_pixel,
                'error_pct': error_pct,
                'method': method
            })

        except Exception as e:
            print(f"  -{variant}: ✗ EXCEPTION - {str(e)[:40]}")
            results.append({
                'record': record_id,
                'variant': variant,
                'success': False,
                'mv_to_pixel': 0,
                'error_pct': 999,
                'method': 'exception'
            })

# Analysis
print("\n" + "="*80)
print("RESULTS SUMMARY - IMPROVED DETECTOR")
print("="*80)

results_df = pd.DataFrame(results)

# Overall success rate
total_images = len(results_df)
successful_images = results_df['success'].sum()
success_rate = successful_images / total_images * 100 if total_images > 0 else 0

print(f"\nOverall Success Rate: {successful_images}/{total_images} ({success_rate:.1f}%)")

if success_rate >= 90:
    print("\n🎉 🎉 🎉 SUCCESS! OVER 90% - $200 TIP EARNED! 🎉 🎉 🎉")
elif success_rate >= 85:
    print(f"\n✓ Great progress! {success_rate:.1f}% (close to 90% target)")
else:
    print(f"\n⚠ More work needed: {success_rate:.1f}% (target: 90%)")

# Success rate by variant
print(f"\n{'Variant':<10} {'Success Rate':<20} {'Avg Error':<15} {'Median mv':<15}")
print("-"*80)

for variant in DEGRADED_VARIANTS:
    variant_data = results_df[results_df['variant'] == variant]

    if len(variant_data) == 0:
        continue

    variant_success = variant_data['success'].sum()
    variant_total = len(variant_data)
    variant_rate = variant_success / variant_total * 100

    valid_data = variant_data[variant_data['mv_to_pixel'] > 0]
    avg_error = valid_data['error_pct'].mean() if len(valid_data) > 0 else 999
    median_mv = valid_data['mv_to_pixel'].median() if len(valid_data) > 0 else 0

    status = "✓" if variant_rate >= 90 else "⚠" if variant_rate >= 70 else "✗"
    print(f"-{variant:<9} {status} {variant_success}/{variant_total} ({variant_rate:5.1f}%)    "
          f"err={avg_error:6.1f}%     mv={median_mv:6.1f}")

# Method breakdown
print("\n" + "="*80)
print("METHOD BREAKDOWN")
print("="*80)

for method in results_df['method'].unique():
    method_data = results_df[results_df['method'] == method]
    method_success = method_data['success'].sum()
    method_total = len(method_data)
    method_rate = method_success / method_total * 100 if method_total > 0 else 0

    print(f"{method:15s}: {method_success}/{method_total} ({method_rate:5.1f}%)")

# Compare with previous versions
print("\n" + "="*80)
print("COMPARISON WITH PREVIOUS VERSIONS")
print("="*80)

baseline_df = pd.read_csv('outputs/degraded_dataset_results.csv')
aggressive_df = pd.read_csv('outputs/aggressive_preprocessing_full_results.csv')

baseline_success = baseline_df['success'].sum() / len(baseline_df) * 100
aggressive_success = aggressive_df[aggressive_df['success'] == True].shape[0] / len(aggressive_df) * 100
improved_success = success_rate

print(f"\nBaseline (Document Extract):        {baseline_success:5.1f}%")
print(f"Aggressive Preprocessing:           {aggressive_success:5.1f}%  (+{aggressive_success-baseline_success:4.1f}%)")
print(f"Improved Detector (Current):        {improved_success:5.1f}%  (+{improved_success-aggressive_success:4.1f}%)")
print(f"Total Improvement:                  +{improved_success-baseline_success:4.1f}% from baseline")

# Save results
results_df.to_csv('outputs/improved_detector_results.csv', index=False)
print(f"\n✓ Results saved to: outputs/improved_detector_results.csv")

# Final message
print("\n" + "="*80)
if success_rate >= 90:
    print("🎉 MISSION ACCOMPLISHED! 🎉")
    print(f"Achieved {success_rate:.1f}% success rate (target: 90%)")
    print("Ready to claim the $200 tip!")
else:
    remaining = 90 - success_rate
    print(f"Current: {success_rate:.1f}% | Target: 90% | Gap: {remaining:.1f}%")
    print("Analyzing remaining failures for next iteration...")
print("="*80)
