#!/usr/bin/env python3
"""
Test layout-based lead detection on multiple training IDs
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
print("TESTING LAYOUT-BASED LEAD DETECTION")
print("="*80)

# Test on multiple clean images from different records
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]
random.seed(42)
sample_records = random.sample(all_records, min(10, len(all_records)))

# Use clean variant
test_variant = "0001"

print(f"\nTesting on {len(sample_records)} records (variant -{test_variant})...")
print("-"*80)

results = []

for idx, record_id in enumerate(sample_records, 1):
    print(f"\n[{idx}/{len(sample_records)}] Processing {record_id[:12]}...")

    img_path = Path(f"data/train/{record_id}/{record_id}-{test_variant}.png")

    if not img_path.exists():
        print(f"  ✗ Image not found")
        continue

    try:
        # Load image
        img_original = cv2.imread(str(img_path))

        if img_original is None:
            print("  ✗ Failed to load image")
            continue

        # Preprocess for grid detection
        img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

        # Detect grid
        grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

        print(f"  Grid: mv={grid_result['mv_to_pixel']:.1f}, "
              f"H:{len(grid_result['h_lines'])} V:{len(grid_result['v_lines'])} lines")

        # Extract ECG signals using layout-based detection
        lead_signals = extract_all_leads(img_preprocessed, grid_result,
                                        original_image=img_original,
                                        detection_method='layout',
                                        debug=True)

        if len(lead_signals) > 0:
            print(f"  ✓ Extracted {len(lead_signals)} leads")

            # Show signal ranges
            for lead_name in sorted(lead_signals.keys()):
                signal_mv = lead_signals[lead_name]['signal_mv']
                print(f"    {lead_name:12s}: [{signal_mv.min():6.2f}, {signal_mv.max():6.2f}] mV")

            # Save visualization
            output_path = f"outputs/layout_extraction_{record_id[:8]}.png"
            file_size = visualize_extraction(
                img_original, lead_signals, output_path
            )

            print(f"  Saved: {output_path} ({file_size:.2f} MB)")

            results.append({
                'record': record_id,
                'success': True,
                'num_leads': len(lead_signals),
                'file_size_mb': file_size
            })

        else:
            print(f"  ✗ Failed to extract leads")
            results.append({
                'record': record_id,
                'success': False,
                'num_leads': 0,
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
            'file_size_mb': 0
        })

# Summary
print("\n" + "="*80)
print("LAYOUT DETECTION SUMMARY")
print("="*80)

success_count = sum(1 for r in results if r['success'])
print(f"\nSuccess rate: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")

if success_count > 0:
    lead_counts = [r['num_leads'] for r in results if r['success']]
    avg_leads = np.mean(lead_counts)
    min_leads = min(lead_counts)
    max_leads = max(lead_counts)

    print(f"Leads extracted: avg={avg_leads:.1f}, min={min_leads}, max={max_leads}")

    # Check for standard 12+1 leads
    perfect_count = sum(1 for c in lead_counts if c == 13)
    print(f"Perfect detection (13 leads): {perfect_count}/{success_count} ({perfect_count/success_count*100:.1f}%)")

    avg_file_size = np.mean([r['file_size_mb'] for r in results if r['success']])
    print(f"Avg file size: {avg_file_size:.2f} MB")

    if avg_file_size <= 4.0:
        print("✓ All files under 4MB limit")

print("\n" + "="*80)
print("NEXT STEPS")
print("="*80)
if success_count == len(results) and perfect_count == success_count:
    print("✓ Perfect! Layout detection working on all images")
    print("→ Next: Create full pipeline and test on degraded images")
else:
    print(f"→ Review failures to improve layout detection")
    print(f"→ Check visualization outputs")
