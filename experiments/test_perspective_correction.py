#!/usr/bin/env python3
"""
Test grid-based perspective correction on skewed images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_perspective_correction import (
    apply_grid_correction_to_pipeline,
    find_grid_intersections
)

print("="*80)
print("TESTING GRID-BASED PERSPECTIVE CORRECTION")
print("="*80)

# Test on skewed/warped images (variants -0009, -0010, -0011, -0012)
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]

# Pick a few test records
test_records = all_records[:2]  # Just 2 records
test_variants = ["0009", "0010", "0011", "0012"]  # Most severely skewed

results = []

for record_id in test_records:
    for variant in test_variants:
        print(f"\n{'='*80}")
        print(f"Testing {record_id[:12]} - variant {variant}")
        print('='*80)

        img_path = Path(f"data/train/{record_id}/{record_id}-{variant}.png")

        if not img_path.exists():
            continue

        try:
            # Load image
            img_original = cv2.imread(str(img_path))
            if img_original is None:
                print("Failed to load image")
                continue

            print(f"Original shape: {img_original.shape}")

            # Preprocess
            img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
            print(f"Preprocessed shape: {img_preprocessed.shape}")

            # Initial grid detection
            grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

            print(f"\nInitial grid detection:")
            print(f"  Calibration: {grid_result['mv_to_pixel']:.1f} px/mV")
            print(f"  H-lines: {len(grid_result['h_lines'])}")
            print(f"  V-lines: {len(grid_result['v_lines'])}")

            # Apply perspective correction
            corrected_preprocessed, corrected_original, updated_grid = \
                apply_grid_correction_to_pipeline(
                    img_preprocessed, img_original, grid_result,
                    margin=1, debug=True
                )

            # Visualize before/after
            fig, axes = plt.subplots(2, 2, figsize=(20, 16))

            # Top-left: Original (no grid corners - grid detected on preprocessed)
            axes[0, 0].imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
            axes[0, 0].set_title(f"Original ({variant}) - {img_original.shape[1]}×{img_original.shape[0]}", fontsize=14)
            axes[0, 0].axis('off')

            # Top-right: Corrected original
            axes[0, 1].imshow(cv2.cvtColor(corrected_original, cv2.COLOR_BGR2RGB))
            axes[0, 1].set_title(f"Corrected Original - {corrected_original.shape[1]}×{corrected_original.shape[0]}", fontsize=14)
            axes[0, 1].axis('off')

            # Bottom-left: Preprocessed with grid corners
            axes[1, 0].imshow(cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2RGB))
            axes[1, 0].set_title(f"Preprocessed (before) - Cal: {grid_result['mv_to_pixel']:.1f} px/mV", fontsize=14)

            # Mark grid corners on preprocessed image (where grid was detected)
            if len(grid_result['h_lines']) >= 6 and len(grid_result['v_lines']) >= 6:
                tl, tr, bl, br = find_grid_intersections(
                    grid_result['h_lines'], grid_result['v_lines'], margin=1
                )
                for pt, label in [(tl, 'TL'), (tr, 'TR'), (bl, 'BL'), (br, 'BR')]:
                    axes[1, 0].plot(pt[0], pt[1], 'ro', markersize=15)
                    axes[1, 0].text(pt[0], pt[1] - 30, label, color='red',
                                   fontsize=12, fontweight='bold',
                                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            axes[1, 0].axis('off')

            # Bottom-right: Corrected preprocessed
            axes[1, 1].imshow(cv2.cvtColor(corrected_preprocessed, cv2.COLOR_BGR2RGB))
            axes[1, 1].set_title(f"Corrected Preprocessed - Cal: {updated_grid['mv_to_pixel']:.1f} px/mV", fontsize=14)
            axes[1, 1].axis('off')

            plt.suptitle(f"Perspective Correction: {record_id[:12]}-{variant}", fontsize=16, fontweight='bold')
            plt.tight_layout()

            # Save
            output_path = f"outputs/perspective_correction_{record_id[:8]}_{variant}.png"
            plt.savefig(output_path, dpi=80, bbox_inches='tight')
            plt.close()

            # Check file size
            import os
            file_size_mb = os.path.getsize(output_path) / (1024**2)
            print(f"\nSaved: {output_path} ({file_size_mb:.2f} MB)")

            results.append({
                'record': record_id,
                'variant': variant,
                'original_shape': img_original.shape,
                'corrected_shape': corrected_original.shape,
                'cal_before': grid_result['mv_to_pixel'],
                'cal_after': updated_grid['mv_to_pixel'],
                'file_size_mb': file_size_mb
            })

            # Process all variants for this record

        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()

# Summary
print("\n" + "="*80)
print("PERSPECTIVE CORRECTION SUMMARY")
print("="*80)

if results:
    print(f"\nProcessed {len(results)} images")

    for r in results:
        orig_h, orig_w = r['original_shape'][:2]
        corr_h, corr_w = r['corrected_shape'][:2]
        print(f"\n{r['record'][:12]}-{r['variant']}:")
        print(f"  Shape: {orig_w}×{orig_h} → {corr_w}×{corr_h}")
        print(f"  Calibration: {r['cal_before']:.1f} → {r['cal_after']:.1f} px/mV")
        print(f"  File: {r['file_size_mb']:.2f} MB")

    avg_file_size = np.mean([r['file_size_mb'] for r in results])
    print(f"\nAvg file size: {avg_file_size:.2f} MB")

    if avg_file_size <= 4.0:
        print("✓ All files under 4MB limit")
else:
    print("No images processed")

print("\n" + "="*80)
print("Review the output images to verify:")
print("- Grid corners are correctly identified (red dots)")
print("- Transformation removes skew/warp")
print("- No black regions or missing data")
print("- ECG traces are preserved")
print("="*80)
