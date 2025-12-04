#!/usr/bin/env python3
"""
Test different preprocessing strategies before FFT grid detection
Compare: equalization, denoising, contrast enhancement, etc.
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from grid_frequency_detector import detect_grid_robust
from pathlib import Path
import matplotlib.pyplot as plt

# Test on a degraded image variant
test_record = "1006427285"
variants = ["0001", "0005", "0006", "0009"]  # Clean + degraded

def preprocess_none(img):
    """No preprocessing"""
    return img

def preprocess_equalize(img):
    """Histogram equalization"""
    if len(img.shape) == 3:
        # Convert to YUV, equalize Y channel, convert back
        yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    else:
        return cv2.equalizeHist(img)

def preprocess_clahe(img):
    """Contrast Limited Adaptive Histogram Equalization"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    if len(img.shape) == 3:
        yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
        yuv[:,:,0] = clahe.apply(yuv[:,:,0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    else:
        return clahe.apply(img)

def preprocess_denoise(img):
    """Non-local means denoising"""
    if len(img.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    else:
        return cv2.fastNlMeansDenoising(img, None, 10, 7, 21)

def preprocess_morph(img):
    """Morphological opening to enhance grid"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    morph = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    if len(img.shape) == 3:
        return cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)
    return morph

def preprocess_bilateral(img):
    """Bilateral filter (edge-preserving smoothing)"""
    if len(img.shape) == 3:
        return cv2.bilateralFilter(img, 9, 75, 75)
    else:
        gray_3ch = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        filtered = cv2.bilateralFilter(gray_3ch, 9, 75, 75)
        return cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)

def preprocess_sharpen(img):
    """Sharpen to enhance grid lines"""
    kernel = np.array([[-1,-1,-1],
                       [-1, 9,-1],
                       [-1,-1,-1]])
    if len(img.shape) == 3:
        return cv2.filter2D(img, -1, kernel)
    else:
        return cv2.filter2D(img, -1, kernel)

preprocessing_methods = {
    'None': preprocess_none,
    'Equalize': preprocess_equalize,
    'CLAHE': preprocess_clahe,
    'Denoise': preprocess_denoise,
    'Bilateral': preprocess_bilateral,
    'Sharpen': preprocess_sharpen,
}

print("="*80)
print("TESTING PREPROCESSING STRATEGIES FOR FFT GRID DETECTION")
print("="*80)

results = []

for variant in variants:
    img_path = Path(f"data/train/{test_record}/{test_record}-{variant}.png")

    if not img_path.exists():
        print(f"\n✗ Image not found: {img_path}")
        continue

    print(f"\n{'='*80}")
    print(f"Variant: -{variant} ({img_path.name})")
    print(f"{'='*80}")

    img = cv2.imread(str(img_path))

    # Test each preprocessing method
    for method_name, preprocess_func in preprocessing_methods.items():
        try:
            # Apply preprocessing
            preprocessed = preprocess_func(img.copy())

            # Run FFT detection
            result = detect_grid_robust(preprocessed, debug=False)

            error = abs(result['mv_to_pixel'] - 78.3) / 78.3 * 100

            print(f"  {method_name:12s}: mv_to_pixel={result['mv_to_pixel']:6.1f} "
                  f"(error={error:5.1f}%), lines={len(result['h_lines'])}H/{len(result['v_lines'])}V")

            results.append({
                'variant': variant,
                'method': method_name,
                'mv_to_pixel': result['mv_to_pixel'],
                'error_pct': error,
                'h_lines': len(result['h_lines']),
                'v_lines': len(result['v_lines']),
            })
        except Exception as e:
            print(f"  {method_name:12s}: FAILED - {e}")
            results.append({
                'variant': variant,
                'method': method_name,
                'mv_to_pixel': 0,
                'error_pct': 999,
                'h_lines': 0,
                'v_lines': 0,
            })

# Analyze results
import pandas as pd
results_df = pd.DataFrame(results)

print("\n" + "="*80)
print("SUMMARY BY PREPROCESSING METHOD")
print("="*80)

for method in preprocessing_methods.keys():
    method_data = results_df[results_df['method'] == method]
    valid_data = method_data[method_data['mv_to_pixel'] > 0]

    if len(valid_data) == 0:
        print(f"\n{method}: No valid results")
        continue

    within_10pct = (valid_data['error_pct'] < 10).sum()

    print(f"\n{method}:")
    print(f"  Avg error: {valid_data['error_pct'].mean():.1f}%")
    print(f"  Within 10%: {within_10pct}/{len(valid_data)} ({within_10pct/len(valid_data)*100:.1f}%)")
    print(f"  Avg mv_to_pixel: {valid_data['mv_to_pixel'].mean():.1f}")

# Find best method for degraded images
degraded_results = results_df[results_df['variant'].isin(['0005', '0006', '0009'])]

print("\n" + "="*80)
print("BEST METHODS FOR DEGRADED IMAGES")
print("="*80)

for method in preprocessing_methods.keys():
    method_data = degraded_results[degraded_results['method'] == method]
    valid_data = method_data[method_data['mv_to_pixel'] > 0]

    if len(valid_data) == 0:
        continue

    within_10pct = (valid_data['error_pct'] < 10).sum()
    success_rate = within_10pct / len(valid_data) * 100 if len(valid_data) > 0 else 0

    if success_rate > 30:  # Highlight good methods
        print(f"✓ {method}: {success_rate:.1f}% within 10% error (avg error: {valid_data['error_pct'].mean():.1f}%)")

results_df.to_csv('outputs/preprocessing_comparison.csv', index=False)
print(f"\n✓ Results saved to: outputs/preprocessing_comparison.csv")

# Create visual comparison for one degraded image
print("\nCreating visual comparison...")
variant = "0005"
img_path = Path(f"data/train/{test_record}/{test_record}-{variant}.png")
img = cv2.imread(str(img_path))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, (method_name, preprocess_func) in enumerate(preprocessing_methods.items()):
    preprocessed = preprocess_func(img.copy())

    # Convert for display
    if len(preprocessed.shape) == 3:
        display_img = cv2.cvtColor(preprocessed, cv2.COLOR_BGR2RGB)
    else:
        display_img = preprocessed

    axes[idx].imshow(display_img, cmap='gray' if len(preprocessed.shape) == 2 else None)

    # Get result for this method
    method_result = results_df[(results_df['variant'] == variant) &
                                (results_df['method'] == method_name)]
    if len(method_result) > 0:
        row = method_result.iloc[0]
        axes[idx].set_title(f"{method_name}\nmv={row['mv_to_pixel']:.1f} (err={row['error_pct']:.1f}%)")
    else:
        axes[idx].set_title(method_name)
    axes[idx].axis('off')

plt.tight_layout()

# Save with reduced DPI to keep under 4MB
plt.savefig("outputs/preprocessing_visual_comparison.png", dpi=100, bbox_inches='tight')
print(f"✓ Visual comparison saved to: outputs/preprocessing_visual_comparison.png")

# Check file size
import os
file_size = os.path.getsize("outputs/preprocessing_visual_comparison.png") / (1024**2)
print(f"  File size: {file_size:.2f} MB")
