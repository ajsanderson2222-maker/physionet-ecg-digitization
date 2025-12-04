#!/usr/bin/env python3
"""
Test document extraction + FFT grid detection on degraded images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from document_detector import preprocess_for_grid_detection, extract_document
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import matplotlib.pyplot as plt

# Test on degraded variants
test_record = "1006427285"
variants = ["0001", "0005", "0006", "0009", "0010"]

print("="*80)
print("DOCUMENT EXTRACTION + FFT GRID DETECTION TEST")
print("="*80)

results = []

for variant in variants:
    img_path = Path(f"data/train/{test_record}/{test_record}-{variant}.png")

    if not img_path.exists():
        print(f"\n✗ Image not found: {img_path}")
        continue

    print(f"\n{'='*80}")
    print(f"Variant: -{variant}")
    print(f"{'='*80}")

    img = cv2.imread(str(img_path))
    print(f"Original shape: {img.shape}")

    # Test WITHOUT document extraction
    try:
        result_no_extract = detect_grid_robust(img, debug=False)
        mv_no_extract = result_no_extract['mv_to_pixel']
        error_no_extract = abs(mv_no_extract - 78.3) / 78.3 * 100
        print(f"Without extraction: mv={mv_no_extract:.1f} (error={error_no_extract:.1f}%)")
    except:
        mv_no_extract = 0
        error_no_extract = 999
        print(f"Without extraction: FAILED")

    # Test WITH document extraction
    try:
        preprocessed = preprocess_for_grid_detection(img, debug=True)
        print(f"After extraction: {preprocessed.shape}")

        result_with_extract = detect_grid_robust(preprocessed, debug=False)
        mv_with_extract = result_with_extract['mv_to_pixel']
        error_with_extract = abs(mv_with_extract - 78.3) / 78.3 * 100
        print(f"With extraction:    mv={mv_with_extract:.1f} (error={error_with_extract:.1f}%)")

        improvement = error_no_extract - error_with_extract
        if improvement > 0:
            print(f"✓ IMPROVEMENT: {improvement:.1f}% error reduction")
        elif mv_with_extract > 0:
            print(f"✗ WORSE: {-improvement:.1f}% error increase")

    except Exception as e:
        print(f"With extraction: FAILED - {e}")
        mv_with_extract = 0
        error_with_extract = 999

    results.append({
        'variant': variant,
        'mv_no_extract': mv_no_extract,
        'error_no_extract': error_no_extract,
        'mv_with_extract': mv_with_extract,
        'error_with_extract': error_with_extract,
        'improvement': error_no_extract - error_with_extract,
    })

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"{'Variant':<10} {'No Extract':<15} {'With Extract':<15} {'Improvement':<12}")
print("-"*80)

for r in results:
    no_ext = f"{r['mv_no_extract']:.1f}" if r['mv_no_extract'] > 0 else "FAIL"
    with_ext = f"{r['mv_with_extract']:.1f}" if r['mv_with_extract'] > 0 else "FAIL"
    impr = f"+{r['improvement']:.1f}%" if r['improvement'] > 0 else f"{r['improvement']:.1f}%"

    print(f"-{r['variant']:<9} {no_ext:<15} {with_ext:<15} {impr:<12}")

# Count successes
degraded = [r for r in results if r['variant'] in ['0005', '0006', '0009', '0010']]
improved = [r for r in degraded if r['improvement'] > 0 and r['error_with_extract'] < 20]

print(f"\nDegraded images improved: {len(improved)}/{len(degraded)}")

# Visual comparison for one degraded image
variant = "0005"
img_path = Path(f"data/train/{test_record}/{test_record}-{variant}.png")
img = cv2.imread(str(img_path))

extracted, success = extract_document(img, debug=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Original
axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title(f"Original -{variant}")
axes[0].axis('off')

# Extracted
if success:
    axes[1].imshow(cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"After Document Extraction")
else:
    axes[1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Extraction Failed")
axes[1].axis('off')

plt.tight_layout()
plt.savefig("outputs/document_extraction_comparison.png", dpi=100, bbox_inches='tight')
print(f"\n✓ Visual saved to: outputs/document_extraction_comparison.png")

# Check file size
import os
file_size = os.path.getsize("outputs/document_extraction_comparison.png") / (1024**2)
print(f"  File size: {file_size:.2f} MB")
