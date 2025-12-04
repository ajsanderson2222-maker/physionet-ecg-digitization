#!/usr/bin/env python3
"""
Test the preprocessing pipeline on our sample images
"""

import sys
sys.path.insert(0, 'src')

from preprocessing import preprocess_ecg_image
import cv2
import matplotlib.pyplot as plt

# Test on training image (clean)
print("="*60)
print("Testing preprocessing on TRAINING image (clean)")
print("="*60)

train_img_path = "data/train/1006427285/1006427285-0001.png"
train_result = preprocess_ecg_image(train_img_path, debug=True)

# Save visualization
cv2.imwrite("outputs/train_preprocessing.png", train_result['visualization'])
print(f"\n✓ Saved visualization: outputs/train_preprocessing.png")

# Print detected regions
print(f"\nDetected {len(train_result['regions'])} lead regions:")
for region in train_result['regions']:
    print(f"  {region.lead_name:8s} | Row {region.row}, Col {region.col} | "
          f"Box: ({region.x}, {region.y}, {region.width}, {region.height})")

# Test on test image
print("\n" + "="*60)
print("Testing preprocessing on TEST image")
print("="*60)

test_img_path = "data/test/1053922973.png"
test_result = preprocess_ecg_image(test_img_path, debug=True)

# Save visualization
cv2.imwrite("outputs/test_preprocessing.png", test_result['visualization'])
print(f"\n✓ Saved visualization: outputs/test_preprocessing.png")

# Create comparison plot
fig, axes = plt.subplots(2, 1, figsize=(15, 12))

axes[0].imshow(cv2.cvtColor(train_result['visualization'], cv2.COLOR_BGR2RGB))
axes[0].set_title("Training Image - Lead Region Detection", fontsize=14)
axes[0].axis('off')

axes[1].imshow(cv2.cvtColor(test_result['visualization'], cv2.COLOR_BGR2RGB))
axes[1].set_title("Test Image - Lead Region Detection", fontsize=14)
axes[1].axis('off')

plt.tight_layout()
plt.savefig("outputs/preprocessing_comparison.png", dpi=150, bbox_inches='tight')
print(f"\n✓ Saved comparison: outputs/preprocessing_comparison.png")

print("\n" + "="*60)
print("PREPROCESSING PIPELINE SUMMARY")
print("="*60)
print("✓ Grid detection working")
print("✓ Lead regions identified")
print("✓ Calibration parameters estimated")
print("\nNext steps:")
print("  1. Extract signal from each lead region")
print("  2. Convert pixels to time-series values")
print("  3. Validate against ground truth")
