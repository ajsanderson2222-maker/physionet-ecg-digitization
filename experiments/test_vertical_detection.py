#!/usr/bin/env python3
"""
Test different approaches to vertical line detection
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load the training image
img_path = "data/train/1006427285/1006427285-0001.png"
image = cv2.imread(img_path)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Get grid mask (same as before)
mean_val = np.mean(gray)
threshold_val = min(200, mean_val + 30)
_, grid_mask_threshold = cv2.threshold(gray, int(threshold_val), 255, cv2.THRESH_BINARY)

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lower_pink1 = np.array([0, 20, 180])
upper_pink1 = np.array([10, 100, 255])
lower_pink2 = np.array([160, 20, 180])
upper_pink2 = np.array([180, 100, 255])

pink_mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)
pink_mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)
pink_mask = cv2.bitwise_or(pink_mask1, pink_mask2)
grid_mask = cv2.bitwise_or(grid_mask_threshold, pink_mask)

print("Testing different vertical line detection approaches:\n")

# Approach 1: Smaller kernel (original issue - too long)
kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
result1 = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, kernel1)
proj1 = np.sum(result1, axis=0)
print(f"1. MORPH_OPEN with (1x50) kernel: {np.count_nonzero(proj1)} vertical lines")

# Approach 2: Much smaller kernel
kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
result2 = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, kernel2)
proj2 = np.sum(result2, axis=0)
print(f"2. MORPH_OPEN with (1x20) kernel: {np.count_nonzero(proj2)} vertical lines")

# Approach 3: Even smaller kernel
kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 10))
result3 = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, kernel3)
proj3 = np.sum(result3, axis=0)
print(f"3. MORPH_OPEN with (1x10) kernel: {np.count_nonzero(proj3)} vertical lines")

# Approach 4: Close first to connect gaps, then open
kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
closed = cv2.morphologyEx(grid_mask, cv2.MORPH_CLOSE, kernel_close)
kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 30))
result4 = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)
proj4 = np.sum(result4, axis=0)
print(f"4. CLOSE(1x5) then OPEN(1x30): {np.count_nonzero(proj4)} vertical lines")

# Approach 5: Use erosion with smaller kernel followed by dilation
kernel_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
eroded = cv2.erode(grid_mask, kernel_erode)
kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
result5 = cv2.dilate(eroded, kernel_dilate)
proj5 = np.sum(result5, axis=0)
print(f"5. ERODE(1x15) + DILATE(1x15): {np.count_nonzero(proj5)} vertical lines")

# Approach 6: Hough Line Transform
edges = cv2.Canny(grid_mask, 50, 150, apertureSize=3)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=200, maxLineGap=10)
vertical_lines_hough = []
if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if angle > 80 and angle < 100:  # Nearly vertical
            vertical_lines_hough.append(line)
print(f"6. Hough Line Transform: {len(vertical_lines_hough) if lines is not None else 0} vertical lines")

# Visualize results
fig, axes = plt.subplots(3, 3, figsize=(18, 12))

axes[0, 0].imshow(grid_mask, cmap='gray')
axes[0, 0].set_title("Combined Grid Mask")
axes[0, 0].axis('off')

axes[0, 1].imshow(result1, cmap='gray')
axes[0, 1].set_title(f"1. OPEN (1x50): {np.count_nonzero(proj1)} lines")
axes[0, 1].axis('off')

axes[0, 2].imshow(result2, cmap='gray')
axes[0, 2].set_title(f"2. OPEN (1x20): {np.count_nonzero(proj2)} lines")
axes[0, 2].axis('off')

axes[1, 0].imshow(result3, cmap='gray')
axes[1, 0].set_title(f"3. OPEN (1x10): {np.count_nonzero(proj3)} lines")
axes[1, 0].axis('off')

axes[1, 1].imshow(result4, cmap='gray')
axes[1, 1].set_title(f"4. CLOSE+OPEN: {np.count_nonzero(proj4)} lines")
axes[1, 1].axis('off')

axes[1, 2].imshow(result5, cmap='gray')
axes[1, 2].set_title(f"5. ERODE+DILATE: {np.count_nonzero(proj5)} lines")
axes[1, 2].axis('off')

# Plot projections
axes[2, 0].plot(proj2)
axes[2, 0].set_title("Projection 2 (1x20)")
axes[2, 0].grid(True)

axes[2, 1].plot(proj4)
axes[2, 1].set_title("Projection 4 (CLOSE+OPEN)")
axes[2, 1].grid(True)

axes[2, 2].plot(proj5)
axes[2, 2].set_title("Projection 5 (ERODE+DILATE)")
axes[2, 2].grid(True)

plt.tight_layout()
plt.savefig("outputs/vertical_detection_comparison.png", dpi=150, bbox_inches='tight')
print(f"\n✓ Visualization saved to: outputs/vertical_detection_comparison.png")
