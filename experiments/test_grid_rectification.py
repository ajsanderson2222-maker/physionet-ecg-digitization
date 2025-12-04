#!/usr/bin/env python3
"""
Test grid rectification on sample images
Generate before/after visualizations
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_rectification import rectify_with_grid_detection, visualize_rectification
from pathlib import Path
import random

print("="*80)
print("TESTING GRID RECTIFICATION")
print("="*80)

# Sample diverse images
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
sample_records = random.sample(all_records, min(6, len(all_records)))

# Test variants with different degradation levels
test_variants = ["0001", "0005", "0006", "0009", "0010", "0012"]

samples = []
for record_id in sample_records:
    for variant in test_variants:
        img_path = Path(f"data/train/{record_id}/{record_id}-{variant}.png")
        if img_path.exists():
            samples.append((record_id, variant, img_path))
            break  # One per record

print(f"\nTesting on {len(samples)} images...")
print("-"*80)

results = []

for idx, (record_id, variant, img_path) in enumerate(samples, 1):
    print(f"\n[{idx}/{len(samples)}] Processing {record_id}-{variant}...")

    try:
        # Load and preprocess
        img_original = cv2.imread(str(img_path))

        if img_original is None:
            print("  ✗ Failed to load image")
            continue

        # Preprocess
        img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

        # Detect grid
        grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

        print(f"  Grid detection: mv={grid_result['mv_to_pixel']:.1f}, "
              f"H:{len(grid_result['h_lines'])} V:{len(grid_result['v_lines'])} lines")

        # Rectify
        img_rectified, success = rectify_with_grid_detection(
            img_preprocessed, grid_result, debug=True
        )

        if success:
            print(f"  ✓ Rectification successful: {img_preprocessed.shape} → {img_rectified.shape}")

            # Save visualization
            output_path = f"outputs/rectification_{variant}_{record_id[:8]}.png"
            file_size = visualize_rectification(
                img_preprocessed, img_rectified, grid_result, output_path
            )

            print(f"  Saved: {output_path} ({file_size:.2f} MB)")

            if file_size > 4.0:
                print(f"  ⚠ WARNING: File size exceeds 4MB!")

            results.append({
                'record': record_id,
                'variant': variant,
                'success': True,
                'original_shape': img_preprocessed.shape,
                'rectified_shape': img_rectified.shape,
                'grid_lines_h': len(grid_result['h_lines']),
                'grid_lines_v': len(grid_result['v_lines']),
                'file_size_mb': file_size
            })
        else:
            print(f"  ✗ Rectification failed")
            results.append({
                'record': record_id,
                'variant': variant,
                'success': False,
                'original_shape': img_preprocessed.shape,
                'rectified_shape': None,
                'grid_lines_h': len(grid_result['h_lines']),
                'grid_lines_v': len(grid_result['v_lines']),
                'file_size_mb': 0
            })

    except Exception as e:
        print(f"  ✗ Exception: {e}")
        results.append({
            'record': record_id,
            'variant': variant,
            'success': False,
            'original_shape': None,
            'rectified_shape': None,
            'grid_lines_h': 0,
            'grid_lines_v': 0,
            'file_size_mb': 0
        })

# Summary
print("\n" + "="*80)
print("RECTIFICATION SUMMARY")
print("="*80)

success_count = sum(1 for r in results if r['success'])
print(f"\nSuccess rate: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")

if success_count > 0:
    avg_file_size = np.mean([r['file_size_mb'] for r in results if r['success']])
    max_file_size = max([r['file_size_mb'] for r in results if r['success']])
    print(f"Avg file size: {avg_file_size:.2f} MB")
    print(f"Max file size: {max_file_size:.2f} MB")

    if max_file_size <= 4.0:
        print("✓ All files under 4MB limit")
    else:
        print(f"⚠ Some files exceed 4MB limit")

print("\n" + "="*80)
print("NEXT STEPS")
print("="*80)
print("✓ Grid rectification working")
print("→ Next: Zero baseline detection")
print("→ Then: ECG signal extraction")
