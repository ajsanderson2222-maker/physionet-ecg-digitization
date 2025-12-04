#!/usr/bin/env python3
"""
Test FFT grid detection on random sample from full training dataset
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
print(f"Total training records: {len(train_meta)}")

# Get unique record IDs
record_ids = train_meta['id'].unique()
print(f"Unique record IDs: {len(record_ids)}")

# Sample random records for testing
random.seed(42)
n_samples = min(20, len(record_ids))  # Test 20 random images
sample_ids = random.sample(list(record_ids), n_samples)

print(f"\nTesting FFT grid detection on {n_samples} random images...")
print("="*80)

results = []

for record_id in tqdm(sample_ids, desc="Processing"):
    # Find first available image variant for this record
    record_dir = Path(f"data/train/{record_id}")

    if not record_dir.exists():
        continue

    # Try to find -0001 (clean) version first, otherwise take any PNG
    image_files = list(record_dir.glob("*.png"))

    if len(image_files) == 0:
        continue

    # Prefer -0001 (clean digital)
    clean_version = [f for f in image_files if '-0001.png' in f.name]
    img_path = clean_version[0] if clean_version else image_files[0]

    try:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Run FFT detection
        result = detect_grid_robust(img, debug=False)

        results.append({
            'record_id': record_id,
            'image_path': str(img_path),
            'h_spacing': result['h_spacing'],
            'v_spacing': result['v_spacing'],
            'h_lines': len(result['h_lines']),
            'v_lines': len(result['v_lines']),
            'pixels_per_mm': result['pixels_per_mm'],
            'mv_to_pixel': result['mv_to_pixel'],
            'image_shape': img.shape,
        })
    except Exception as e:
        print(f"\n✗ Error processing {record_id}: {e}")
        continue

# Convert to DataFrame for analysis
results_df = pd.DataFrame(results)

print("\n" + "="*80)
print("RESULTS SUMMARY")
print("="*80)

if len(results_df) == 0:
    print("No results to analyze!")
    sys.exit(1)

print(f"\nSuccessfully processed: {len(results_df)}/{n_samples} images")
print(f"\nCalibration Statistics (mv_to_pixel):")
print(f"  Mean:   {results_df['mv_to_pixel'].mean():.2f}")
print(f"  Median: {results_df['mv_to_pixel'].median():.2f}")
print(f"  Std:    {results_df['mv_to_pixel'].std():.2f}")
print(f"  Min:    {results_df['mv_to_pixel'].min():.2f}")
print(f"  Max:    {results_df['mv_to_pixel'].max():.2f}")
print(f"\nExpected from winning solution: 78.3")

print(f"\nGrid Spacing Statistics:")
print(f"  H-spacing mean: {results_df['h_spacing'].mean():.2f} ± {results_df['h_spacing'].std():.2f}")
print(f"  V-spacing mean: {results_df['v_spacing'].mean():.2f} ± {results_df['v_spacing'].std():.2f}")

print(f"\nLine Detection Statistics:")
print(f"  H-lines mean: {results_df['h_lines'].mean():.1f} ± {results_df['h_lines'].std():.1f}")
print(f"  V-lines mean: {results_df['v_lines'].mean():.1f} ± {results_df['v_lines'].std():.1f}")

# Check calibration accuracy
results_df['error_pct'] = abs(results_df['mv_to_pixel'] - 78.3) / 78.3 * 100
within_5pct = (results_df['error_pct'] < 5).sum()
within_10pct = (results_df['error_pct'] < 10).sum()

print(f"\nCalibration Accuracy:")
print(f"  Within 5% of 78.3:  {within_5pct}/{len(results_df)} ({within_5pct/len(results_df)*100:.1f}%)")
print(f"  Within 10% of 78.3: {within_10pct}/{len(results_df)} ({within_10pct/len(results_df)*100:.1f}%)")

# Show worst cases
print(f"\nWorst Calibration Errors:")
worst_cases = results_df.nlargest(5, 'error_pct')[['record_id', 'mv_to_pixel', 'error_pct', 'h_lines', 'v_lines']]
for idx, row in worst_cases.iterrows():
    print(f"  {row['record_id']}: mv_to_pixel={row['mv_to_pixel']:.1f} (error={row['error_pct']:.1f}%), "
          f"lines: {row['h_lines']}H/{row['v_lines']}V")

# Save detailed results
results_df.to_csv('outputs/fft_grid_detection_results.csv', index=False)
print(f"\n✓ Detailed results saved to: outputs/fft_grid_detection_results.csv")
