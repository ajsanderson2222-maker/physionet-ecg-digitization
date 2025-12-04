#!/usr/bin/env python3
"""
Test OCR on ECG images to read lead labels
"""

import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt

# Initialize EasyOCR reader (English only for speed)
print("Initializing EasyOCR...")
reader = easyocr.Reader(['en'], gpu=False)  # Set gpu=True if CUDA is available
print("✓ EasyOCR initialized")

# Load test image
img_path = "data/train/1006427285/1006427285-0001.png"
img = cv2.imread(img_path)

print(f"\nImage shape: {img.shape}")

# Test OCR on a specific region (upper left, should contain "I" or similar)
# Let's extract a small region that should contain a lead label
h, w = img.shape[:2]

# Sample region: top-left quadrant (should have "I" label)
test_region = img[200:300, 10:100]

print("\n" + "="*60)
print("TESTING OCR ON SAMPLE REGION")
print("="*60)

# Run OCR
results = reader.readtext(test_region)

print(f"\nOCR Results for sample region:")
for (bbox, text, prob) in results:
    print(f"  Text: '{text}' (confidence: {prob:.2f})")
    print(f"  Bbox: {bbox}")

# Visualize the sample region with detected text
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].imshow(cv2.cvtColor(test_region, cv2.COLOR_BGR2RGB))
axes[0].set_title("Sample Region")
axes[0].axis('off')

# Draw bounding boxes on detected text
vis_region = test_region.copy()
for (bbox, text, prob) in results:
    pts = np.array(bbox, dtype=np.int32)
    cv2.polylines(vis_region, [pts], True, (0, 255, 0), 2)
    # Put text label
    cv2.putText(vis_region, text, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2)

axes[1].imshow(cv2.cvtColor(vis_region, cv2.COLOR_BGR2RGB))
axes[1].set_title("OCR Detection")
axes[1].axis('off')

plt.tight_layout()
plt.savefig("outputs/ocr_test_sample.png", dpi=150, bbox_inches='tight')
print("\n✓ Visualization saved to: outputs/ocr_test_sample.png")

# Now test on full image to find all lead labels
print("\n" + "="*60)
print("RUNNING OCR ON FULL IMAGE")
print("="*60)

# Run OCR on full image
full_results = reader.readtext(img)

print(f"\nFound {len(full_results)} text regions")

# Filter for likely lead labels (short text, high confidence)
lead_keywords = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
lead_detections = []

for (bbox, text, prob) in full_results:
    # Clean up text
    text_clean = text.strip().upper()

    # Check if it matches any lead keyword
    if text_clean in lead_keywords and prob > 0.3:
        lead_detections.append((bbox, text_clean, prob))
        print(f"  Lead detected: {text_clean} at {bbox[0]} (confidence: {prob:.2f})")

print(f"\n✓ Detected {len(lead_detections)} lead labels")

# Expected: 12 unique leads (or 13 if II appears twice for rhythm strip)
expected_leads = set(lead_keywords)
detected_leads = set([text for _, text, _ in lead_detections])

print(f"\nExpected leads: {sorted(expected_leads)}")
print(f"Detected leads: {sorted(detected_leads)}")
print(f"Missing leads: {sorted(expected_leads - detected_leads)}")
print(f"Extra detections: {sorted(detected_leads - expected_leads)}")
