#!/usr/bin/env python3
"""
Compare different image degradation types for the same ECG record
"""

import matplotlib.pyplot as plt
from PIL import Image
import os

record_id = "1006427285"
base_path = f"data/train/{record_id}"

# Image types available
image_types = {
    "0001": "Clean Digital (Original)",
    "0003": "Color Scan (Printed)",
    "0004": "B&W Scan (Printed)",
}

# Check which images we have
available_images = {}
for code, desc in image_types.items():
    img_path = f"{base_path}/{record_id}-{code}.png"
    if os.path.exists(img_path):
        available_images[code] = (desc, img_path)

print(f"Found {len(available_images)} image types")

# Create comparison visualization
n_images = len(available_images)
fig, axes = plt.subplots(n_images, 1, figsize=(15, 5 * n_images))

if n_images == 1:
    axes = [axes]

for idx, (code, (desc, img_path)) in enumerate(sorted(available_images.items())):
    img = Image.open(img_path)
    axes[idx].imshow(img)
    axes[idx].set_title(f"{code}: {desc} | Size: {img.size} | Mode: {img.mode}")
    axes[idx].axis('off')

    # Print file size
    size_mb = os.path.getsize(img_path) / (1024 * 1024)
    print(f"{code} ({desc}): {img.size} pixels, {size_mb:.2f} MB")

plt.tight_layout()
plt.savefig("data/image_types_comparison.png", dpi=100, bbox_inches='tight')
print(f"\nComparison saved to: data/image_types_comparison.png")

print("\n" + "="*60)
print("KEY INSIGHT:")
print("="*60)
print("✓ All these images represent THE SAME ECG signal!")
print("✓ Ground truth CSV is identical for all variants")
print("✓ Model must be robust to various degradations")
print("✓ Test set likely contains mix of all types")
