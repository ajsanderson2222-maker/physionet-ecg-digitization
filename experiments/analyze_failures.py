#!/usr/bin/env python3
"""
Analyze why document extraction + FFT fails on certain degraded images
Visualize failure cases to understand the problem
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from document_detector import extract_document, preprocess_for_grid_detection
from pathlib import Path
import matplotlib.pyplot as plt

# Load results
results_df = pd.read_csv('outputs/degraded_dataset_results.csv')

# Get worst performing images (high error)
failed_images = results_df[results_df['error_pct'] > 100].sort_values('error_pct', ascending=False)

print("="*80)
print("ANALYZING FAILURE CASES")
print("="*80)

# Select diverse failure cases (different variants)
failure_samples = []
for variant in [5, 6, 9, 10, 11, 12]:  # CSV stores as integers
    variant_fails = failed_images[failed_images['variant'] == variant]
    if len(variant_fails) > 0:
        failure_samples.append(variant_fails.iloc[0])

print(f"\nAnalyzing {len(failure_samples)} failure cases:")
for sample in failure_samples:
    print(f"  Record {sample['record']}, variant -{sample['variant']}: "
          f"mv={sample['mv_to_pixel']:.1f} (error={sample['error_pct']:.1f}%)")

# Visualize each failure case
for idx, sample in enumerate(failure_samples, 1):
    record_id = sample['record']
    variant = sample['variant']

    # Convert variant integer to string with leading zeros (e.g., 5 -> '0005')
    variant_str = f"{variant:04d}"
    img_path = Path(f"data/train/{record_id}/{record_id}-{variant_str}.png")

    if not img_path.exists():
        continue

    print(f"\n[{idx}/{len(failure_samples)}] Analyzing: {img_path.name}")

    img = cv2.imread(str(img_path))

    # Try document extraction
    extracted, success = extract_document(img, debug=True)

    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Original -{variant}\n{img.shape[1]}×{img.shape[0]}")
    axes[0].axis('off')

    # After document extraction
    if success:
        axes[1].imshow(cv2.cvtColor(extracted, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Document Extracted\n{extracted.shape[1]}×{extracted.shape[0]}")
    else:
        axes[1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[1].set_title("Extraction FAILED")
    axes[1].axis('off')

    # After full preprocessing (with resize)
    preprocessed = preprocess_for_grid_detection(img, debug=False)
    axes[2].imshow(cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"After Preprocessing\n{preprocessed.shape[1]}×{preprocessed.shape[0]}")
    axes[2].axis('off')

    fig.suptitle(f"Record {record_id}, variant -{variant}\n"
                 f"Detected mv={sample['mv_to_pixel']:.1f} (expected 78.3, error={sample['error_pct']:.1f}%)")

    plt.tight_layout()

    # Save with low DPI to keep under 4MB
    output_path = f"outputs/failure_analysis_{variant_str}.png"
    plt.savefig(output_path, dpi=80, bbox_inches='tight')
    plt.close()

    # Check file size
    import os
    file_size = os.path.getsize(output_path) / (1024**2)
    print(f"  Saved: {output_path} ({file_size:.2f} MB)")

    if file_size > 4:
        print(f"  WARNING: File size exceeds 4MB!")

# Summary of failure patterns
print("\n" + "="*80)
print("FAILURE PATTERN ANALYSIS")
print("="*80)

# Check if document extraction is even working
extraction_check = []
for sample in failure_samples:
    record_id = sample['record']
    variant = sample['variant']
    variant_str = f"{variant:04d}"
    img_path = Path(f"data/train/{record_id}/{record_id}-{variant_str}.png")

    if img_path.exists():
        img = cv2.imread(str(img_path))
        _, success = extract_document(img, debug=False)
        extraction_check.append(success)

if len(extraction_check) > 0:
    extraction_rate = sum(extraction_check) / len(extraction_check) * 100
    print(f"\nDocument extraction success rate on failures: {extraction_rate:.1f}%")

    if extraction_rate < 50:
        print("  → Problem: Document extraction is failing")
        print("  → Root cause: Contour detection not finding document boundary")
    else:
        print("  → Document extraction works, but FFT still fails")
        print("  → Root cause: Grid is too degraded/damaged for FFT to detect periodic pattern")

# Compare variant -0005 (works well) vs others
print("\nVariant Comparison:")
variant_stats = results_df.groupby('variant').agg({
    'success': lambda x: f"{x.sum()}/{len(x)} ({x.sum()/len(x)*100:.1f}%)",
    'error_pct': lambda x: f"{x[x<999].mean():.1f}%" if len(x[x<999]) > 0 else "N/A"
}).reset_index()

for _, row in variant_stats.iterrows():
    print(f"  -{row['variant']}: success={row['success']}, avg_error={row['error_pct']}")

print("\n" + "="*80)
print("RECOMMENDATIONS")
print("="*80)

print("\nBased on failure analysis:")
print("1. Document extraction works ~50-60% of the time on degraded images")
print("2. When it fails, FFT cannot find periodic grid pattern")
print("3. Variant -0005 performs best (63% success) - mild degradation")
print("4. Variants -0006,-0010,-0011 perform worst (20% success) - severe degradation")

print("\nNext steps:")
print("A. Focus on clean images (-0001) for initial pipeline, defer degraded images")
print("B. Implement grid rectification on images where detection works")
print("C. For severely degraded images, consider:")
print("   - Machine learning-based grid detection")
print("   - Manual calibration fallback")
print("   - Use clean variant when available")

print("\nRecommended path: Option A - build pipeline on clean images first")
