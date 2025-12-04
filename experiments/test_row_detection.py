#!/usr/bin/env python3
"""
Test row detection on corrected ECG images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from row_detection import detect_baseline_in_row
from grid_masking import refine_row_bounds_with_masking

print("="*80)
print("TESTING ROW DETECTION")
print("="*80)

# Test on a few images
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]

test_records = all_records[:3]
test_variant = "0001"  # Clean images first

for idx, record_id in enumerate(test_records, 1):
    print(f"\n[{idx}/{len(test_records)}] Testing {record_id[:12]}")
    print("-"*80)

    img_path = Path(f"data/train/{record_id}/{record_id}-{test_variant}.png")

    if not img_path.exists():
        print("Image not found")
        continue

    try:
        # Load and preprocess
        img_original = cv2.imread(str(img_path))
        img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

        # Detect grid
        grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)
        print(f"Grid: {grid_result['mv_to_pixel']:.1f} px/mV, "
              f"H:{len(grid_result['h_lines'])} V:{len(grid_result['v_lines'])}")

        # Apply perspective correction
        corrected_preprocessed, corrected_original, updated_grid = \
            apply_grid_correction_to_pipeline(
                img_preprocessed, img_original, grid_result,
                margin=1, debug=False
            )

        print(f"Corrected: {corrected_original.shape[1]}×{corrected_original.shape[0]}, "
              f"cal={updated_grid['mv_to_pixel']:.1f} px/mV")

        # Detect rows using waveform activity
        rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=True)

        if len(rows) == 0:
            print("Failed to detect rows")
            continue

        # Detect baseline for each row
        for row in rows:
            row_image = corrected_original[row['y_start']:row['y_end'],
                                          row['x_start']:row['x_end']]
            baseline_local = detect_baseline_in_row(row_image, debug=True)
            row['baseline_y_local'] = baseline_local
            row['baseline_y_global'] = row['y_start'] + baseline_local

        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))

        # Left: Original corrected image
        axes[0].imshow(cv2.cvtColor(corrected_original, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Corrected Image - {record_id[:12]}", fontsize=14)
        axes[0].axis('off')

        # Right: With detected rows and baselines
        axes[1].imshow(cv2.cvtColor(corrected_original, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Detected Rows & Baselines", fontsize=14)

        colors = ['red', 'green', 'blue', 'orange']

        for row, color in zip(rows, colors):
            # Draw row boundary
            rect = Rectangle(
                (row['x_start'], row['y_start']),
                row['x_end'] - row['x_start'],
                row['y_end'] - row['y_start'],
                fill=False, edgecolor=color, linewidth=3, linestyle='-'
            )
            axes[1].add_patch(rect)

            # Draw baseline
            baseline_y = row['baseline_y_global']
            axes[1].plot([row['x_start'], row['x_end']],
                        [baseline_y, baseline_y],
                        color=color, linewidth=2, linestyle='--', alpha=0.8)

            # Label
            label_text = f"Row {row['row_index']}: {row['lead_names']}"
            if row['is_rhythm_strip']:
                label_text += " (rhythm)"

            axes[1].text(row['x_start'] + 20, row['y_start'] + 30,
                        label_text,
                        color=color, fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        axes[1].axis('off')

        plt.tight_layout()

        # Save with lower DPI for smaller file size
        output_path = f"outputs/row_detection_{record_id[:8]}.png"
        plt.savefig(output_path, dpi=60, bbox_inches='tight')
        plt.close()

        import os
        file_size_mb = os.path.getsize(output_path) / (1024**2)

        # If still too large, reduce DPI further
        if file_size_mb > 1.0:
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
            axes[0].imshow(cv2.cvtColor(corrected_original, cv2.COLOR_BGR2RGB))
            axes[0].set_title(f"Corrected Image - {record_id[:12]}", fontsize=14)
            axes[0].axis('off')

            axes[1].imshow(cv2.cvtColor(corrected_original, cv2.COLOR_BGR2RGB))
            axes[1].set_title(f"Detected Rows & Baselines", fontsize=14)

            for row, color in zip(rows, colors):
                rect = Rectangle(
                    (row['x_start'], row['y_start']),
                    row['x_end'] - row['x_start'],
                    row['y_end'] - row['y_start'],
                    fill=False, edgecolor=color, linewidth=3, linestyle='-'
                )
                axes[1].add_patch(rect)

                baseline_y = row['baseline_y_global']
                axes[1].plot([row['x_start'], row['x_end']],
                            [baseline_y, baseline_y],
                            color=color, linewidth=2, linestyle='--', alpha=0.8)

                label_text = f"Row {row['row_index']}: {row['lead_names']}"
                if row['is_rhythm_strip']:
                    label_text += " (rhythm)"

                axes[1].text(row['x_start'] + 20, row['y_start'] + 30,
                            label_text,
                            color=color, fontsize=12, fontweight='bold',
                            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

            axes[1].axis('off')
            plt.tight_layout()
            plt.savefig(output_path, dpi=50, bbox_inches='tight')
            plt.close()
            file_size_mb = os.path.getsize(output_path) / (1024**2)

        print(f"\nSaved: {output_path} ({file_size_mb:.2f} MB)")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("Review the output images to verify:")
print("- Row boundaries are correctly identified (colored boxes)")
print("- Baselines (dashed lines) are positioned correctly")
print("- 3 main rows + 1 rhythm strip detected")
print("="*80)
