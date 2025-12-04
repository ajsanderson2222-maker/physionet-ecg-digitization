#!/usr/bin/env python3
"""
Test OCR-based lead detection
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import random

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from lead_detection_ocr import detect_lead_labels_ocr, define_extraction_regions, visualize_lead_detection
from ecg_extraction import extract_all_leads, visualize_extraction

print("="*80)
print("TESTING OCR-BASED LEAD DETECTION")
print("="*80)

# Test on a single clean image first
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
record_id = random.choice(all_records)

test_variant = "0001"
img_path = Path(f"data/train/{record_id}/{record_id}-{test_variant}.png")

print(f"\nTesting on: {record_id}")
print("-"*80)

# Load image
img_original = cv2.imread(str(img_path))

if img_original is None:
    print("Failed to load image")
    sys.exit(1)

print(f"Image shape: {img_original.shape}")

# Preprocess for grid detection
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

# Detect grid
print("\n1. Detecting grid...")
grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)
print(f"   Grid: mv={grid_result['mv_to_pixel']:.1f}, "
      f"H:{len(grid_result['h_lines'])} V:{len(grid_result['v_lines'])} lines")

# Detect lead labels using OCR
print("\n2. Detecting lead labels with OCR...")
detected_leads = detect_lead_labels_ocr(img_original, debug=True)

if len(detected_leads) == 0:
    print("   ✗ No leads detected!")
    sys.exit(1)

# Define extraction regions
print("\n3. Defining extraction regions...")
regions = define_extraction_regions(detected_leads, img_original.shape,
                                   grid_result, debug=True)

# Visualize detection
print("\n4. Saving visualization...")
viz_path = f"outputs/ocr_lead_detection_{record_id[:8]}.png"
file_size = visualize_lead_detection(img_original, detected_leads, regions, viz_path)
print(f"   Saved: {viz_path} ({file_size:.2f} MB)")

# Extract signals using OCR-detected regions
print("\n5. Extracting ECG signals...")
lead_signals = extract_all_leads(img_preprocessed, grid_result,
                                original_image=img_original,
                                use_ocr=True, debug=True)

print(f"\n   ✓ Extracted {len(lead_signals)} leads")

# Save extraction visualization
extraction_path = f"outputs/ocr_ecg_extraction_{record_id[:8]}.png"
file_size = visualize_extraction(img_original, lead_signals, extraction_path)
print(f"   Saved: {extraction_path} ({file_size:.2f} MB)")

# Summary
print("\n" + "="*80)
print("OCR LEAD DETECTION SUMMARY")
print("="*80)
print(f"✓ Detected {len(detected_leads)} lead labels")
print(f"✓ Defined {len(regions)} extraction regions")
print(f"✓ Extracted {len(lead_signals)} signals")

# Show signal ranges
print("\nSignal ranges:")
for lead_name, data in sorted(lead_signals.items()):
    signal_mv = data['signal_mv']
    print(f"  {lead_name:12s}: [{signal_mv.min():6.2f}, {signal_mv.max():6.2f}] mV")

print("\n" + "="*80)
