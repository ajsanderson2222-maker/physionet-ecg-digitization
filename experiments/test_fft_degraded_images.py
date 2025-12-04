#!/usr/bin/env python3
"""
Test FFT grid detection on the most degraded/warped image variants
Image types -0005, -0006, -0009, -0010, -0011, -0012
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import random
from tqdm import tqdm

# Load training metadata
train_meta = pd.read_csv("data/train.csv")
record_ids = train_meta['id'].unique()

# Sample random records for testing
random.seed(42)
n_records = min(10, len(record_ids))
sample_ids = random.sample(list(record_ids), n_records)

# Target the most degraded variants
degraded_variants = ['0005', '0006', '0009', '0010', '0011', '0012']

print("="*80)
print("TESTING FFT ON MOST DEGRADED/WARPED IMAGE VARIANTS")
print(f"Variants: -0005, -0006, -0009, -0010, -0011, -0012")
print("="*80)

results = []

for record_id in tqdm(sample_ids, desc="Processing records"):
    record_dir = Path(f"data/train/{record_id}")

    if not record_dir.exists():
        continue

    # Test each degraded variant
    for variant in degraded_variants:
        image_files = list(record_dir.glob(f"*-{variant}.png"))

        if len(image_files) == 0:
            continue

        img_path = image_files[0]

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Run FFT detection
            result = detect_grid_robust(img, debug=False)

            results.append({
                'record_id': record_id,
                'variant': variant,
                'image_path': str(img_path),
                'h_spacing': result['h_spacing'],
                'v_spacing': result['v_spacing'],
                'h_lines': len(result['h_lines']),
                'v_lines': len(result['v_lines']),
                'pixels_per_mm': result['pixels_per_mm'],
                'mv_to_pixel': result['mv_to_pixel'],
            })
        except Exception as e:
            print(f"\n✗ Error processing {record_id}-{variant}: {e}")
            results.append({
                'record_id': record_id,
                'variant': variant,
                'image_path': str(img_path),
                'h_spacing': 0,
                'v_spacing': 0,
                'h_lines': 0,
                'v_lines': 0,
                'pixels_per_mm': 0,
                'mv_to_pixel': 0,
            })
            continue

# Convert to DataFrame
results_df = pd.DataFrame(results)

print("\n" + "="*80)
print("RESULTS BY VARIANT")
print("="*80)

# Group by variant
for variant in degraded_variants:
    variant_data = results_df[results_df['variant'] == variant]

    if len(variant_data) == 0:
        print(f"\n-{variant}: No images found")
        continue

    # Filter out failures (mv_to_pixel == 0)
    valid_data = variant_data[variant_data['mv_to_pixel'] > 0]
    failed_count = len(variant_data) - len(valid_data)

    print(f"\n-{variant}: {len(valid_data)}/{len(variant_data)} successful")

    if len(valid_data) > 0:
        print(f"  mv_to_pixel: {valid_data['mv_to_pixel'].mean():.2f} ± {valid_data['mv_to_pixel'].std():.2f}")
        print(f"  H-lines: {valid_data['h_lines'].mean():.1f} ± {valid_data['h_lines'].std():.1f}")
        print(f"  V-lines: {valid_data['v_lines'].mean():.1f} ± {valid_data['v_lines'].std():.1f}")

        # Check accuracy
        errors = abs(valid_data['mv_to_pixel'] - 78.3) / 78.3 * 100
        within_10pct = (errors < 10).sum()
        print(f"  Within 10% of 78.3: {within_10pct}/{len(valid_data)} ({within_10pct/len(valid_data)*100:.1f}%)")

    if failed_count > 0:
        print(f"  ✗ FAILED: {failed_count} images")

print("\n" + "="*80)
print("OVERALL STATISTICS")
print("="*80)

valid_results = results_df[results_df['mv_to_pixel'] > 0]
failed_results = results_df[results_df['mv_to_pixel'] == 0]

print(f"\nTotal processed: {len(results_df)}")
print(f"Successful: {len(valid_results)} ({len(valid_results)/len(results_df)*100:.1f}%)")
print(f"Failed: {len(failed_results)} ({len(failed_results)/len(results_df)*100:.1f}%)")

if len(valid_results) > 0:
    print(f"\nCalibration (mv_to_pixel) - Valid Results:")
    print(f"  Mean:   {valid_results['mv_to_pixel'].mean():.2f}")
    print(f"  Median: {valid_results['mv_to_pixel'].median():.2f}")
    print(f"  Std:    {valid_results['mv_to_pixel'].std():.2f}")
    print(f"  Min:    {valid_results['mv_to_pixel'].min():.2f}")
    print(f"  Max:    {valid_results['mv_to_pixel'].max():.2f}")

    errors = abs(valid_results['mv_to_pixel'] - 78.3) / 78.3 * 100
    within_5pct = (errors < 5).sum()
    within_10pct = (errors < 10).sum()
    within_20pct = (errors < 20).sum()

    print(f"\nAccuracy vs Expected (78.3):")
    print(f"  Within 5%:  {within_5pct}/{len(valid_results)} ({within_5pct/len(valid_results)*100:.1f}%)")
    print(f"  Within 10%: {within_10pct}/{len(valid_results)} ({within_10pct/len(valid_results)*100:.1f}%)")
    print(f"  Within 20%: {within_20pct}/{len(valid_results)} ({within_20pct/len(valid_results)*100:.1f}%)")

# Show worst cases
if len(valid_results) > 0:
    valid_results['error_pct'] = abs(valid_results['mv_to_pixel'] - 78.3) / 78.3 * 100
    print(f"\nWorst Calibration Errors:")
    worst = valid_results.nlargest(min(5, len(valid_results)), 'error_pct')[
        ['record_id', 'variant', 'mv_to_pixel', 'error_pct', 'h_lines', 'v_lines']
    ]
    for idx, row in worst.iterrows():
        print(f"  {row['record_id']}-{row['variant']}: {row['mv_to_pixel']:.1f} (error={row['error_pct']:.1f}%), "
              f"lines: {row['h_lines']:.0f}H/{row['v_lines']:.0f}V")

# Save results
results_df.to_csv('outputs/fft_degraded_images_results.csv', index=False)
print(f"\n✓ Detailed results saved to: outputs/fft_degraded_images_results.csv")
