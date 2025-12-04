#!/usr/bin/env python3
"""
Debug script to visualize what our grid detection is actually seeing
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from preprocessing import ECGPreprocessor

# Load test image
img_path = "data/train/1006427285/1006427285-0001.png"
img = cv2.imread(img_path)

print(f"Image shape: {img.shape}")
print(f"Image dtype: {img.dtype}")
print(f"Image range: [{img.min()}, {img.max()}]")

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Show what different processing steps reveal
fig, axes = plt.subplots(3, 3, figsize=(18, 15))

# 1. Original image
axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0, 0].set_title("Original Image")
axes[0, 0].axis('off')

# 2. Grayscale
axes[0, 1].imshow(gray, cmap='gray')
axes[0, 1].set_title(f"Grayscale (mean={gray.mean():.1f})")
axes[0, 1].axis('off')

# 3. HSV Value channel (brightness)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
axes[0, 2].imshow(hsv[:, :, 2], cmap='gray')
axes[0, 2].set_title("HSV Value Channel")
axes[0, 2].axis('off')

# 4. Simple threshold (current approach)
mean_val = np.mean(gray)
threshold_val = min(200, mean_val + 30)
_, simple_thresh = cv2.threshold(gray, int(threshold_val), 255, cv2.THRESH_BINARY)
axes[1, 0].imshow(simple_thresh, cmap='gray')
axes[1, 0].set_title(f"Threshold at {int(threshold_val)}")
axes[1, 0].axis('off')

# 5. Inverted threshold (grid is LIGHTER than background)
_, inv_thresh = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
axes[1, 1].imshow(inv_thresh, cmap='gray')
axes[1, 1].set_title("Threshold at 230 (high values)")
axes[1, 1].axis('off')

# 6. Pink color detection
lower_pink1 = np.array([0, 20, 180])
upper_pink1 = np.array([10, 100, 255])
lower_pink2 = np.array([160, 20, 180])
upper_pink2 = np.array([180, 100, 255])

pink_mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
pink_mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
pink_mask = cv2.bitwise_or(pink_mask1, pink_mask2)
axes[1, 2].imshow(pink_mask, cmap='gray')
axes[1, 2].set_title("Pink Color Detection")
axes[1, 2].axis('off')

# 7. Canny edge detection
median_val = np.median(gray)
lower_canny = int(max(0, 0.66 * median_val))
upper_canny = int(min(255, 1.33 * median_val))
edges = cv2.Canny(gray, lower_canny, upper_canny)
axes[2, 0].imshow(edges, cmap='gray')
axes[2, 0].set_title(f"Canny Edges ({lower_canny}, {upper_canny})")
axes[2, 0].axis('off')

# 8. Histogram of grayscale values
axes[2, 1].hist(gray.ravel(), bins=256, range=(0, 256), color='black', alpha=0.7)
axes[2, 1].axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.1f}')
axes[2, 1].axvline(threshold_val, color='blue', linestyle='--', label=f'Threshold: {threshold_val:.1f}')
axes[2, 1].set_title("Grayscale Histogram")
axes[2, 1].legend()
axes[2, 1].set_xlabel("Pixel Value")
axes[2, 1].set_ylabel("Frequency")

# 9. Try better grid isolation: look for pixels that are NOT white and NOT black (the grid)
# Grid should be in middle range (180-240), signal is dark (0-100), background is white (240-255)
_, grid_isolation = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
_, signal_removal = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)
grid_only = cv2.bitwise_and(grid_isolation, signal_removal)
axes[2, 2].imshow(grid_only, cmap='gray')
axes[2, 2].set_title("Grid Isolation (180-240 range)")
axes[2, 2].axis('off')

plt.tight_layout()
plt.savefig("outputs/grid_detection_debug.png", dpi=150, bbox_inches='tight')
print("\n✓ Debug visualization saved to: outputs/grid_detection_debug.png")

# Analyze a small region to understand pixel values
print("\n" + "="*60)
print("PIXEL VALUE ANALYSIS")
print("="*60)

# Sample a region that should contain grid (middle of image)
h, w = img.shape[:2]
sample_region = gray[h//2:h//2+100, w//2:w//2+100]

print(f"\nSample region stats:")
print(f"  Min: {sample_region.min()}")
print(f"  Max: {sample_region.max()}")
print(f"  Mean: {sample_region.mean():.1f}")
print(f"  Median: {np.median(sample_region):.1f}")
print(f"  Std: {sample_region.std():.1f}")

# Find most common pixel values
unique, counts = np.unique(sample_region, return_counts=True)
sorted_idx = np.argsort(counts)[::-1]
print(f"\nMost common pixel values in sample:")
for i in range(min(10, len(unique))):
    idx = sorted_idx[i]
    print(f"  Value {unique[idx]:3d}: {counts[idx]:5d} pixels ({100*counts[idx]/sample_region.size:.1f}%)")

# Check what percentage of pixels are in "grid" range
grid_range = (sample_region >= 180) & (sample_region <= 240)
print(f"\nPixels in grid range (180-240): {grid_range.sum()} ({100*grid_range.sum()/sample_region.size:.1f}%)")
