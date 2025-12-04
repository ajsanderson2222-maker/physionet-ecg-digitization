#!/usr/bin/env python3
"""
Test document extraction + FFT grid detection on random sample of degraded images
Goal: Understand success rate across full dataset
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from document_detector import preprocess_for_grid_detection
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import random

# Sample settings
NUM_RECORDS = 30  # Test on 30 random records
DEGRADED_VARIANTS = ["0005", "0006", "0009", "0010", "0011", "0012"]
TARGET_MV = 78.3
ACCEPTABLE_ERROR = 10  # 10% error threshold

print("="*80)
print(f"TESTING DOCUMENT EXTRACTION + FFT ON {NUM_RECORDS} RANDOM RECORDS")
print(f"Degraded variants: {', '.join(['-'+v for v in DEGRADED_VARIANTS])}")
print("="*80)

# Get all training records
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
                print(f"  -{variant}: Failed to load image")
                results.append({
                    'record': record_id,
                    'variant': variant,
                    'success': False,
                    'mv_to_pixel': 0,
                    'error_pct': 999,
                    'reason': 'load_failed'
                })
                continue

            # Apply document extraction + preprocessing
            preprocessed = preprocess_for_grid_detection(img, debug=False)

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
            print(f"  -{variant}: ✗ FAILED - {e}")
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
print("RESULTS SUMMARY")
print("="*80)

import pandas as pd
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

    # Calculate avg error only for valid results (mv_to_pixel > 0)
    valid_data = variant_data[variant_data['mv_to_pixel'] > 0]
    avg_error = valid_data['error_pct'].mean() if len(valid_data) > 0 else 999
    median_mv = valid_data['mv_to_pixel'].median() if len(valid_data) > 0 else 0

    status = "✓" if variant_rate >= 70 else "✗"
    print(f"-{variant:<9} {status} {variant_success}/{variant_total} ({variant_rate:5.1f}%)    "
          f"err={avg_error:6.1f}%     mv={median_mv:6.1f}")

# Common failure reasons
print("\nFailure Analysis:")
failed_data = results_df[~results_df['success']]
if len(failed_data) > 0:
    # Group by reason
    failure_counts = failed_data['reason'].value_counts()
    for reason, count in failure_counts.head(5).items():
        print(f"  {reason}: {count} images ({count/len(failed_data)*100:.1f}% of failures)")
else:
    print("  No failures!")

# Error distribution
valid_results = results_df[results_df['mv_to_pixel'] > 0]
if len(valid_results) > 0:
    print("\nError Distribution (valid detections only):")
    print(f"  Mean error:   {valid_results['error_pct'].mean():.1f}%")
    print(f"  Median error: {valid_results['error_pct'].median():.1f}%")
    print(f"  Std dev:      {valid_results['error_pct'].std():.1f}%")
    print(f"  Min error:    {valid_results['error_pct'].min():.1f}%")
    print(f"  Max error:    {valid_results['error_pct'].max():.1f}%")

# Identify worst-performing records
print("\nWorst Performing Records (avg error > 20%):")
record_errors = results_df.groupby('record').agg({
    'error_pct': 'mean',
    'success': 'sum'
}).reset_index()
record_errors['total'] = results_df.groupby('record').size().values
worst_records = record_errors[record_errors['error_pct'] > 20].sort_values('error_pct', ascending=False)

if len(worst_records) > 0:
    for _, row in worst_records.head(10).iterrows():
        print(f"  {row['record']}: avg error={row['error_pct']:.1f}%, "
              f"success={int(row['success'])}/{int(row['total'])}")
else:
    print("  None - all records perform well!")

# Save results
results_df.to_csv('outputs/degraded_dataset_results.csv', index=False)
print(f"\n✓ Full results saved to: outputs/degraded_dataset_results.csv")

# Decision recommendation
print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

if success_rate >= 70:
    print(f"✓ SUCCESS RATE {success_rate:.1f}% - Proceed with current approach")
    print("  Document extraction + FFT is working well for degraded images")
elif success_rate >= 50:
    print(f"⚠ MODERATE SUCCESS {success_rate:.1f}% - Consider improvements")
    print("  Current approach works but may benefit from additional preprocessing")
else:
    print(f"✗ LOW SUCCESS {success_rate:.1f}% - Need alternative approach")
    print("  Document extraction + FFT insufficient for degraded images")
