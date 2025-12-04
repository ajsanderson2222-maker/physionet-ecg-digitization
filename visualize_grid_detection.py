#!/usr/bin/env python3
"""
Visualize grid detection results to verify quality
Show original, preprocessed, and detected grid overlays
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Load results to find interesting cases
results_df = pd.read_csv('outputs/improved_detector_results.csv')

# Select diverse samples: successes from each variant
samples = []
for variant in [5, 6, 9, 10, 11, 12]:
    variant_data = results_df[results_df['variant'] == variant]
    if len(variant_data) > 0:
        # Get one corrected and one uncorrected example if possible
        sample = variant_data.iloc[0]  # First one
        samples.append(sample)

print("Creating visualizations for", len(samples), "samples...")

for idx, sample in enumerate(samples, 1):
    record_id = str(sample['record'])
    variant = sample['variant']
    variant_str = f"{variant:04d}"

    img_path = Path(f"data/train/{record_id}/{record_id}-{variant_str}.png")

    if not img_path.exists():
        continue

    print(f"\n[{idx}/{len(samples)}] Processing {record_id}-{variant_str}...")

    # Load and process
    img_original = cv2.imread(str(img_path))
    img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

    # Detect grid with debug info
    result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=True)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Original image
    axes[0, 0].imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f"Original Image\nRecord {record_id}, Variant -{variant_str}\n"
                         f"{img_original.shape[1]}×{img_original.shape[0]}")
    axes[0, 0].axis('off')

    # 2. After preprocessing
    axes[0, 1].imshow(cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f"After Aggressive Preprocessing\n{img_preprocessed.shape[1]}×{img_preprocessed.shape[0]}")
    axes[0, 1].axis('off')

    # 3. Detected grid overlay on preprocessed image
    img_with_grid = img_preprocessed.copy()

    # Draw detected horizontal lines (red)
    h_lines = result.get('h_lines', [])
    for y in h_lines[:50]:  # Limit to first 50 lines
        cv2.line(img_with_grid, (0, int(y)), (img_with_grid.shape[1], int(y)),
                (0, 0, 255), 1)

    # Draw detected vertical lines (blue)
    v_lines = result.get('v_lines', [])
    for x in v_lines[:50]:  # Limit to first 50 lines
        cv2.line(img_with_grid, (int(x), 0), (int(x), img_with_grid.shape[0]),
                (255, 0, 0), 1)

    axes[1, 0].imshow(cv2.cvtColor(img_with_grid, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f"Detected Grid Lines\n"
                         f"H: {len(h_lines)} lines, V: {len(v_lines)} lines\n"
                         f"Method: {result.get('method', 'unknown')}")
    axes[1, 0].axis('off')

    # 4. Detection info text
    axes[1, 1].axis('off')

    info_text = f"""GRID DETECTION RESULTS

Record: {record_id}
Variant: -{variant_str}
Method: {result.get('method', 'unknown')}

CALIBRATION:
  Horizontal spacing: {result['h_spacing']:.2f} px
  Vertical spacing: {result['v_spacing']:.2f} px
  Pixels per mm: {result['pixels_per_mm']:.2f}

  mv_to_pixel: {result['mv_to_pixel']:.2f}
  Expected: 78.3
  Error: {abs(result['mv_to_pixel']-78.3)/78.3*100:.1f}%

DETECTED LINES:
  Horizontal: {len(h_lines)} lines
  Vertical: {len(v_lines)} lines

SAMPLE LINE POSITIONS:
  H: {[int(y) for y in h_lines[:10]]}...
  V: {[int(x) for x in v_lines[:10]]}...

SUCCESS: {sample['success']}
"""

    axes[1, 1].text(0.05, 0.95, info_text, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Save with low DPI to keep under 4MB
    output_path = f"outputs/grid_viz_{variant_str}_{record_id[:8]}.png"
    plt.savefig(output_path, dpi=80, bbox_inches='tight')
    plt.close()

    # Check file size
    import os
    file_size = os.path.getsize(output_path) / (1024**2)
    print(f"  Saved: {output_path} ({file_size:.2f} MB)")

    if file_size > 4:
        print(f"  WARNING: File exceeds 4MB!")

print("\n✓ Visualizations complete!")
print("Check outputs/grid_viz_*.png to inspect grid detection quality")
