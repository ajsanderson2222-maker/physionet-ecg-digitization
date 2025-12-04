#!/usr/bin/env python3
"""
Test advanced preprocessing techniques on degraded images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from advanced_preprocessing import (
    preprocess_degraded_aggressive,
    preprocess_with_dewarping,
    enhance_grid_lines,
    perspective_correction_aggressive
)
from document_detector import preprocess_for_grid_detection
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import pandas as pd

# Load previous test results to find worst performers
results_df = pd.read_csv('outputs/degraded_dataset_results.csv')

# Get worst performing images from each variant
worst_cases = []
for variant in [6, 9, 10, 11]:  # Focus on worst variants
    variant_data = results_df[results_df['variant'] == variant]
    worst = variant_data.nlargest(3, 'error_pct')
    worst_cases.extend(worst.to_dict('records')[:1])  # Take 1 worst per variant

print("="*80)
print("TESTING ADVANCED PREPROCESSING TECHNIQUES")
print("="*80)
print(f"\nTesting on {len(worst_cases)} worst-case images")
print("-"*80)

TARGET_MV = 78.3
ACCEPTABLE_ERROR = 10

preprocessing_methods = {
    'Baseline (Doc Extract)': lambda img: preprocess_for_grid_detection(img, debug=False),
    'Aggressive': lambda img: preprocess_degraded_aggressive(img, debug=False),
    'Dewarping Focus': lambda img: preprocess_with_dewarping(img, debug=False),
}

results = []

for case_idx, case in enumerate(worst_cases, 1):
    record_id = case['record']
    variant = case['variant']
    variant_str = f"{variant:04d}"
    baseline_error = case['error_pct']

    img_path = Path(f"data/train/{record_id}/{record_id}-{variant_str}.png")

    if not img_path.exists():
        continue

    print(f"\n[{case_idx}/{len(worst_cases)}] Record {record_id}, variant -{variant_str}")
    print(f"  Baseline error: {baseline_error:.1f}%")

    img = cv2.imread(str(img_path))

    for method_name, preprocess_func in preprocessing_methods.items():
        try:
            # Apply preprocessing
            preprocessed = preprocess_func(img.copy())

            # Run FFT detection
            result = detect_grid_robust(preprocessed, debug=False)
            mv_to_pixel = result['mv_to_pixel']
            error_pct = abs(mv_to_pixel - TARGET_MV) / TARGET_MV * 100
            success = error_pct < ACCEPTABLE_ERROR

            status = "✓" if success else "✗"
            improvement = baseline_error - error_pct

            print(f"  {status} {method_name:25s}: mv={mv_to_pixel:6.1f} "
                  f"(err={error_pct:5.1f}%, Δ{improvement:+6.1f}%)")

            results.append({
                'record': record_id,
                'variant': variant,
                'method': method_name,
                'mv_to_pixel': mv_to_pixel,
                'error_pct': error_pct,
                'success': success,
                'improvement': improvement
            })

        except Exception as e:
            print(f"  ✗ {method_name:25s}: FAILED - {str(e)[:50]}")
            results.append({
                'record': record_id,
                'variant': variant,
                'method': method_name,
                'mv_to_pixel': 0,
                'error_pct': 999,
                'success': False,
                'improvement': 0
            })

# Summary
print("\n" + "="*80)
print("SUMMARY BY METHOD")
print("="*80)

results_df = pd.DataFrame(results)

for method in preprocessing_methods.keys():
    method_data = results_df[results_df['method'] == method]
    valid_data = method_data[method_data['mv_to_pixel'] > 0]

    if len(valid_data) == 0:
        print(f"\n{method}: No valid results")
        continue

    success_count = valid_data['success'].sum()
    avg_error = valid_data['error_pct'].mean()
    avg_improvement = method_data['improvement'].mean()

    print(f"\n{method}:")
    print(f"  Success rate: {success_count}/{len(valid_data)} ({success_count/len(valid_data)*100:.1f}%)")
    print(f"  Avg error: {avg_error:.1f}%")
    print(f"  Avg improvement: {avg_improvement:+.1f}%")

    if avg_improvement > 20:
        print(f"  ✓ SIGNIFICANT IMPROVEMENT!")

# Find best method
best_method = None
best_improvement = -999
for method in preprocessing_methods.keys():
    method_data = results_df[results_df['method'] == method]
    avg_improvement = method_data['improvement'].mean()
    if avg_improvement > best_improvement:
        best_improvement = avg_improvement
        best_method = method

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

if best_improvement > 50:
    print(f"✓ {best_method} shows significant improvement (+{best_improvement:.1f}% avg)")
    print("  Recommend: Test this method on full degraded dataset")
elif best_improvement > 20:
    print(f"⚠ {best_method} shows moderate improvement (+{best_improvement:.1f}% avg)")
    print("  Recommend: Further refinement needed")
else:
    print(f"✗ Best method ({best_method}) shows minimal improvement (+{best_improvement:.1f}% avg)")
    print("  Recommend: Try alternative approaches (Hough lines, ML-based detection)")

# Save results
results_df.to_csv('outputs/advanced_preprocessing_results.csv', index=False)
print(f"\n✓ Results saved to: outputs/advanced_preprocessing_results.csv")
