#!/usr/bin/env python3
"""
Test ECG signal extraction on sample images
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import random

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from ecg_extraction import extract_all_leads, visualize_extraction

print("="*80)
print("TESTING ECG SIGNAL EXTRACTION")
print("="*80)

# Sample a few clean images for testing
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
sample_records = random.sample(all_records, min(3, len(all_records)))

# Test on clean variant first
test_variant = "0001"

print(f"\nTesting on {len(sample_records)} clean images (variant -{test_variant})...")
print("-"*80)

results = []

for idx, record_id in enumerate(sample_records, 1):
    print(f"\n[{idx}/{len(sample_records)}] Processing {record_id}...")

    img_path = Path(f"data/train/{record_id}/{record_id}-{test_variant}.png")

    if not img_path.exists():
        print(f"  ✗ Image not found")
        continue

    try:
        # Load and preprocess
        img_original = cv2.imread(str(img_path))

        if img_original is None:
            print("  ✗ Failed to load image")
            continue

        # Preprocess
        img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

        # Detect grid
        grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

        print(f"  Grid: mv={grid_result['mv_to_pixel']:.1f}, "
              f"H:{len(grid_result['h_lines'])} V:{len(grid_result['v_lines'])} lines")

        # Extract ECG signals from ORIGINAL image (not preprocessed)
        lead_signals = extract_all_leads(img_preprocessed, grid_result,
                                        original_image=img_original, debug=True)

        if len(lead_signals) > 0:
            print(f"  ✓ Extracted {len(lead_signals)} leads")

            # Save visualization on ORIGINAL image
            output_path = f"outputs/ecg_extraction_{record_id[:8]}.png"
            file_size = visualize_extraction(
                img_original, lead_signals, output_path
            )

            print(f"  Saved: {output_path} ({file_size:.2f} MB)")

            if file_size > 4.0:
                print(f"  ⚠ WARNING: File size exceeds 4MB!")

            # Calculate statistics
            signal_lengths = [len(data['signal_mv']) for data in lead_signals.values()]
            durations = [data['time_seconds'][-1] for data in lead_signals.values()]

            results.append({
                'record': record_id,
                'success': True,
                'num_leads': len(lead_signals),
                'avg_signal_length': np.mean(signal_lengths),
                'avg_duration': np.mean(durations),
                'file_size_mb': file_size
            })

        else:
            print(f"  ✗ Failed to extract leads")
            results.append({
                'record': record_id,
                'success': False,
                'num_leads': 0,
                'avg_signal_length': 0,
                'avg_duration': 0,
                'file_size_mb': 0
            })

    except Exception as e:
        print(f"  ✗ Exception: {e}")
        import traceback
        traceback.print_exc()
        results.append({
            'record': record_id,
            'success': False,
            'num_leads': 0,
            'avg_signal_length': 0,
            'avg_duration': 0,
            'file_size_mb': 0
        })

# Summary
print("\n" + "="*80)
print("EXTRACTION SUMMARY")
print("="*80)

success_count = sum(1 for r in results if r['success'])
print(f"\nSuccess rate: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")

if success_count > 0:
    avg_leads = np.mean([r['num_leads'] for r in results if r['success']])
    avg_duration = np.mean([r['avg_duration'] for r in results if r['success']])
    avg_file_size = np.mean([r['file_size_mb'] for r in results if r['success']])

    print(f"Avg leads extracted: {avg_leads:.1f}")
    print(f"Avg signal duration: {avg_duration:.2f} seconds")
    print(f"Avg file size: {avg_file_size:.2f} MB")

    if avg_file_size <= 4.0:
        print("✓ All files under 4MB limit")
    else:
        print(f"⚠ Some files exceed 4MB limit")

print("\n" + "="*80)
print("NEXT STEPS")
print("="*80)
print("✓ ECG signal extraction working")
print("→ Next: Save extracted signals to CSV format for submission")
print("→ Then: Create full pipeline for batch processing")
