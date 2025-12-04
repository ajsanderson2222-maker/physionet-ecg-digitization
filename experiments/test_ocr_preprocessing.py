#!/usr/bin/env python3
"""
Test OCR preprocessing to see what the image looks like
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import random

# Test on a single image
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
record_id = random.choice(all_records)

test_variant = "0001"
img_path = Path(f"data/train/{record_id}/{record_id}-{test_variant}.png")

# Load image
img_original = cv2.imread(str(img_path))
height, width = img_original.shape[:2]

# Crop like we do for OCR
header_height = int(height * 0.15)
label_width = int(width * 0.15)
search_region = img_original[header_height:, :label_width, :]

print(f"Original search region shape: {search_region.shape}")

# Save original search region
cv2.imwrite("outputs/ocr_search_region_original.png", search_region)
print("Saved: outputs/ocr_search_region_original.png")

# Convert to grayscale
gray = cv2.cvtColor(search_region, cv2.COLOR_BGR2GRAY)
cv2.imwrite("outputs/ocr_search_region_gray.png", gray)
print("Saved: outputs/ocr_search_region_gray.png")

# Try different thresholds
# Threshold 127
_, binary_127 = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
cv2.imwrite("outputs/ocr_search_region_thresh127.png", binary_127)
print("Saved: outputs/ocr_search_region_thresh127.png")

# OTSU threshold
_, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imwrite("outputs/ocr_search_region_otsu.png", binary_otsu)
print("Saved: outputs/ocr_search_region_otsu.png")

# Adaptive threshold
adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 11, 2)
cv2.imwrite("outputs/ocr_search_region_adaptive.png", adaptive)
print("Saved: outputs/ocr_search_region_adaptive.png")

# Inverted (text dark on light background)
_, binary_inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
cv2.imwrite("outputs/ocr_search_region_inv.png", binary_inv)
print("Saved: outputs/ocr_search_region_inv.png")

print("\nCheck the outputs folder to see which preprocessing works best")
