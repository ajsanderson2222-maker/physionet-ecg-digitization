#!/usr/bin/env python3
"""
Test complete ECG extraction pipeline
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import extract_all_leads
from signal_extractor import extract_lead_signal
from submission_formatter import save_submission, format_ground_truth


print("="*80)
print("TESTING ECG EXTRACTION PIPELINE")
print("="*80)

# Test on one record
train_dir = Path("data/train")
test_record = "11842146"
test_variant = "0001"

print(f"\nTesting on record: {test_record}")
print("-"*80)

# Load image
img_path = Path(f"data/train/{test_record}/{test_record}-{test_variant}.png")
img_original = cv2.imread(str(img_path))

# Step 1: Preprocess
print("\n[1/7] Preprocessing...")
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

# Step 2: Detect grid
print("[2/7] Detecting grid...")
grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)
print(f"  Grid: {grid_result['mv_to_pixel']:.1f} px/mV")

# Step 3: Apply perspective correction
print("[3/7] Applying perspective correction...")
corrected_preprocessed, corrected_original, updated_grid = \
    apply_grid_correction_to_pipeline(
        img_preprocessed, img_original, grid_result,
        margin=1, debug=False
    )
print(f"  Corrected: {corrected_original.shape[1]}×{corrected_original.shape[0]}")

# Step 4: Detect rows
print("[4/7] Detecting rows...")
rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)
print(f"  Detected {len(rows)} rows")

# Step 5: Extract leads
print("[5/7] Extracting leads...")
leads = extract_all_leads(corrected_original, rows)
print(f"  Extracted {len(leads)} leads: {list(leads.keys())}")

# Step 6: Extract signals
print("[6/7] Extracting signals...")

# Load ground truth to determine target sample count
gt_csv_path = Path(f"data/train/{test_record}/{test_record}.csv")
gt_df = pd.read_csv(gt_csv_path)
target_samples = len(gt_df)

print(f"  Target samples: {target_samples}")

lead_signals = {}
for lead_name, lead_data in leads.items():
    try:
        signal = extract_lead_signal(lead_data, updated_grid, target_samples=target_samples)
        lead_signals[lead_name] = signal
        print(f"  {lead_name:4s}: {len(signal)} samples, "
              f"range [{signal.min():.3f}, {signal.max():.3f}] mV")
    except Exception as e:
        print(f"  {lead_name:4s}: FAILED - {e}")

# Step 7: Save results
print("[7/7] Saving results...")

# Save submission format
output_path = f"outputs/extracted_{test_record}.csv"
save_submission(test_record, lead_signals, output_path)
print(f"  Saved: {output_path}")

# Create visualization
print("\nCreating visualization...")
fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

lead_order = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

for idx, lead_name in enumerate(lead_order):
    ax = axes[idx]

    if lead_name in lead_signals:
        # Plot extracted signal
        signal = lead_signals[lead_name]
        time = np.arange(len(signal)) / 500.0  # Assuming 500 Hz
        ax.plot(time, signal, 'b-', linewidth=0.8, label='Extracted')

        # Plot ground truth if available
        if lead_name in gt_df.columns and not gt_df[lead_name].isna().all():
            gt_signal = gt_df[lead_name].dropna().values
            gt_time = np.arange(len(gt_signal)) / 500.0
            ax.plot(gt_time, gt_signal, 'r--', linewidth=0.8, alpha=0.7, label='Ground Truth')

        ax.set_title(f'Lead {lead_name}', fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude (mV)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, f'{lead_name}\nNot extracted',
                ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')

plt.tight_layout()
viz_path = f"outputs/signals_{test_record}.png"
plt.savefig(viz_path, dpi=100, bbox_inches='tight')
plt.close()

print(f"  Saved: {viz_path}")

print("\n" + "="*80)
print("EXTRACTION COMPLETE")
print("="*80)
