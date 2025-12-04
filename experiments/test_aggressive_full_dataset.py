#!/usr/bin/env python3
"""
Test aggressive preprocessing on full degraded dataset
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import random
import pandas as pd

# Sample settings
NUM_RECORDS = 30  # Same 30 records as before for comparison
DEGRADED_VARIANTS = ["0005", "0006", "0009", "0010", "0011", "0012"]
TARGET_MV = 78.3
ACCEPTABLE_ERROR = 10

print("="*80)
print(f"TESTING AGGRESSIVE PREPROCESSING ON FULL DEGRADED DATASET")
print(f"Testing {NUM_RECORDS} records × {len(DEGRADED_VARIANTS)} variants = {NUM_RECORDS * len(DEGRADED_VARIANTS)} images")
print("="*80)

# Use same random seed as before for fair comparison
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
                    'reason': 'load_failed'
                })
                continue

            # Apply AGGRESSIVE preprocessing
            preprocessed = preprocess_degraded_aggressive(img, debug=False)

            # Run FFT grid detection
            result = detect_grid_robust(preprocessed, debug=False)
            mv_to_pixel = result['mv_to_pixel']
            error_pct = abs(mv_to_pixel - TARGET_MV) / TARGET_MV * 100

            success = error_pct < ACCEPTABLE_ERROR

            status = "✓" if success else "✗"
            print(f"  -{variant}: {status} mv={mv_to_pixel:6.1f} (error={error_pct:5.1f}%)")

            results.append({
                'record': record_id,
                'variant': variant,
                'success': success,
                'mv_to_pixel': mv_to_pixel,
                'error_pct': error_pct,
                'reason': 'ok' if success else 'high_error'
            })

        except Exception as e:
            print(f"  -{variant}: ✗ FAILED - {str(e)[:30]}")
            results.append({
                'record': record_id,
                'variant': variant,
                'success': False,
                'mv_to_pixel': 0,
                'error_pct': 999,
                'reason': str(e)[:50]
            })

# Analysis
print("\n" + "="*80)
print("RESULTS SUMMARY - AGGRESSIVE PREPROCESSING")
print("="*80)

results_df = pd.DataFrame(results)

# Overall success rate
total_images = len(results_df)
successful_images = results_df['success'].sum()
success_rate = successful_images / total_images * 100 if total_images > 0 else 0

print(f"\nOverall Success Rate: {successful_images}/{total_images} ({success_rate:.1f}%)")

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

    # Calculate avg error only for valid results
    valid_data = variant_data[variant_data['mv_to_pixel'] > 0]
    avg_error = valid_data['error_pct'].mean() if len(valid_data) > 0 else 999
    median_mv = valid_data['mv_to_pixel'].median() if len(valid_data) > 0 else 0

    status = "✓" if variant_rate >= 70 else "⚠" if variant_rate >= 50 else "✗"
    print(f"-{variant:<9} {status} {variant_success}/{variant_total} ({variant_rate:5.1f}%)    "
          f"err={avg_error:6.1f}%     mv={median_mv:6.1f}")

# Compare with baseline
print("\n" + "="*80)
print("COMPARISON WITH BASELINE (Document Extraction)")
print("="*80)

baseline_df = pd.read_csv('outputs/degraded_dataset_results.csv')

# Convert variant to string for comparison
baseline_df['variant'] = baseline_df['variant'].apply(lambda x: f"{x:04d}")

print(f"\n{'Variant':<10} {'Baseline':<20} {'Aggressive':<20} {'Improvement':<15}")
print("-"*80)

for variant in DEGRADED_VARIANTS:
    # Baseline stats
    baseline_variant = baseline_df[baseline_df['variant'] == variant]
    baseline_success = baseline_variant['success'].sum()
    baseline_total = len(baseline_variant)
    baseline_rate = baseline_success / baseline_total * 100 if baseline_total > 0 else 0

    # Aggressive stats
    aggressive_variant = results_df[results_df['variant'] == variant]
    aggressive_success = aggressive_variant['success'].sum()
    aggressive_total = len(aggressive_variant)
    aggressive_rate = aggressive_success / aggressive_total * 100 if aggressive_total > 0 else 0

    improvement = aggressive_rate - baseline_rate

    status = "✓" if improvement > 0 else "✗"
    print(f"-{variant:<9} {baseline_success}/{baseline_total} ({baseline_rate:5.1f}%)    "
          f"{aggressive_success}/{aggressive_total} ({aggressive_rate:5.1f}%)    "
          f"{status} {improvement:+5.1f}%")

# Overall improvement
baseline_overall = baseline_df['success'].sum() / len(baseline_df) * 100
aggressive_overall = success_rate
overall_improvement = aggressive_overall - baseline_overall

print(f"\n{'OVERALL':<10} {baseline_df['success'].sum()}/{len(baseline_df)} ({baseline_overall:5.1f}%)    "
      f"{successful_images}/{total_images} ({aggressive_overall:5.1f}%)    "
      f"{'✓' if overall_improvement > 0 else '✗'} {overall_improvement:+5.1f}%")

# Error distribution
valid_results = results_df[results_df['mv_to_pixel'] > 0]
if len(valid_results) > 0:
    print("\nError Distribution (valid detections only):")
    print(f"  Mean error:   {valid_results['error_pct'].mean():.1f}%")
    print(f"  Median error: {valid_results['error_pct'].median():.1f}%")
    print(f"  Std dev:      {valid_results['error_pct'].std():.1f}%")
    print(f"  Min error:    {valid_results['error_pct'].min():.1f}%")
    print(f"  Max error:    {valid_results['error_pct'].max():.1f}%")

# Save results
results_df.to_csv('outputs/aggressive_preprocessing_full_results.csv', index=False)
print(f"\n✓ Full results saved to: outputs/aggressive_preprocessing_full_results.csv")

# Decision
print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

if aggressive_overall >= 70:
    print(f"✓ SUCCESS: {aggressive_overall:.1f}% success rate with aggressive preprocessing")
    print("  Recommend: Use aggressive preprocessing for degraded images")
elif aggressive_overall >= 50:
    print(f"⚠ MODERATE: {aggressive_overall:.1f}% success rate with aggressive preprocessing")
    print(f"  Improved by {overall_improvement:+.1f}% over baseline ({baseline_overall:.1f}%)")
    print("  Recommend: Use aggressive preprocessing but continue exploring improvements")
else:
    print(f"✗ INSUFFICIENT: {aggressive_overall:.1f}% success rate")
    print("  Need alternative approaches")
