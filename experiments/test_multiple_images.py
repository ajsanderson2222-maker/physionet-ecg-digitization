#!/usr/bin/env python3
"""
Test preprocessing on multiple image variants to ensure robustness
"""

import sys
sys.path.insert(0, 'src')

from preprocessing import preprocess_ecg_image
import cv2
import matplotlib.pyplot as plt
import os

# Test images: different variants of the same ECG
test_images = [
    ("data/train/1006427285/1006427285-0001.png", "Clean Digital"),
    ("data/train/1006427285/1006427285-0003.png", "Color Scan"),
    ("data/train/1006427285/1006427285-0004.png", "B&W Scan"),
]

# Only test existing files
existing_images = [(path, name) for path, name in test_images if os.path.exists(path)]

if len(existing_images) == 0:
    print("No test images found!")
    sys.exit(1)

print("=" * 80)
print(f"TESTING PREPROCESSING ON {len(existing_images)} IMAGE VARIANTS")
print("=" * 80)

results = []
for img_path, img_type in existing_images:
    print(f"\n{'='*80}")
    print(f"Processing: {img_type}")
    print(f"Path: {img_path}")
    print(f"{'='*80}")

    result = preprocess_ecg_image(img_path, debug=True)
    results.append((img_type, result))

    # Summary for this image
    print(f"\n{img_type} Summary:")
    print(f"  Horizontal lines detected: {len(result['horizontal_lines'])}")
    print(f"  Vertical lines detected: {len(result['vertical_lines'])}")
    print(f"  Lead regions detected: {len(result['regions'])}")
    print(f"  Grid spacing (H x V): {result['grid_spacing']['pixels_per_small_box_h']:.1f} x {result['grid_spacing']['pixels_per_small_box_v']:.1f}")

# Create comparison visualization
n_images = len(results)
fig, axes = plt.subplots(n_images, 1, figsize=(15, 6 * n_images))

if n_images == 1:
    axes = [axes]

for idx, (img_type, result) in enumerate(results):
    axes[idx].imshow(cv2.cvtColor(result['visualization'], cv2.COLOR_BGR2RGB))
    axes[idx].set_title(
        f"{img_type} | H-lines: {len(result['horizontal_lines'])} | "
        f"V-lines: {len(result['vertical_lines'])} | "
        f"Regions: {len(result['regions'])}",
        fontsize=12
    )
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig("outputs/multi_image_preprocessing.png", dpi=100, bbox_inches='tight')
print(f"\n{'='*80}")
print(f"✓ Comparison saved to: outputs/multi_image_preprocessing.png")
print(f"{'='*80}")

# Print summary table
print(f"\n{'='*80}")
print("SUMMARY TABLE")
print(f"{'='*80}")
print(f"{'Image Type':<20} {'H-lines':<10} {'V-lines':<10} {'Regions':<10} {'Grid (HxV)':<15}")
print(f"{'-'*80}")
for img_type, result in results:
    h_lines = len(result['horizontal_lines'])
    v_lines = len(result['vertical_lines'])
    regions = len(result['regions'])
    grid_h = result['grid_spacing']['pixels_per_small_box_h']
    grid_v = result['grid_spacing']['pixels_per_small_box_v']
    print(f"{img_type:<20} {h_lines:<10} {v_lines:<10} {regions:<10} {grid_h:.1f}x{grid_v:.1f}")

print(f"\n{'='*80}")
print("VALIDATION CHECKS")
print(f"{'='*80}")

all_passed = True
for img_type, result in results:
    h_lines = len(result['horizontal_lines'])
    v_lines = len(result['vertical_lines'])
    regions = len(result['regions'])

    # Expected values (approximate)
    expected_regions = 13  # 12 leads + long Lead II

    checks = [
        (h_lines > 100, f"{img_type}: Horizontal lines ({h_lines}) should be > 100"),
        (v_lines > 50, f"{img_type}: Vertical lines ({v_lines}) should be > 50"),
        (regions == expected_regions, f"{img_type}: Regions ({regions}) should be {expected_regions}"),
    ]

    for passed, msg in checks:
        status = "✓" if passed else "✗"
        print(f"{status} {msg}")
        if not passed:
            all_passed = False

if all_passed:
    print(f"\n{'='*80}")
    print("🎉 ALL CHECKS PASSED!")
    print(f"{'='*80}")
else:
    print(f"\n{'='*80}")
    print("⚠️  SOME CHECKS FAILED - NEEDS INVESTIGATION")
    print(f"{'='*80}")
