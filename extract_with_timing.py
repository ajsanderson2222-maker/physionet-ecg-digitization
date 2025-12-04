#!/usr/bin/env python3
"""
Extract ECG with correct time segment alignment
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import extract_all_leads
from signal_extractor import extract_lead_signal


# Time segment mapping (which leads appear in which 2.5-second segment)
TIME_SEGMENTS = {
    0: ['I', 'II', 'III'],          # 0.0 - 2.5s
    1: ['aVR', 'aVL', 'aVF'],       # 2.5 - 5.0s
    2: ['V1', 'V2', 'V3'],          # 5.0 - 7.5s
    3: ['V4', 'V5', 'V6']           # 7.5 - 10.0s
}


def extract_full_ecg(img_path: str, record_id: str, fs: int, sig_len: int):
    """
    Extract full ECG with correct time alignment

    Args:
        img_path: Path to ECG image
        record_id: Record ID
        fs: Sampling frequency
        sig_len: Signal length (samples)

    Returns:
        DataFrame in submission format
    """
    print(f"Processing {img_path}")
    print(f"  Record: {record_id}, fs={fs} Hz, duration={sig_len/fs:.1f}s")

    # Load and process image
    img_original = cv2.imread(img_path)
    img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)

    # Detect grid using fixed detector (consistent 1mm lines)
    grid_result = detect_grid_consistent(img_preprocessed, debug=False)
    print(f"  Grid: {grid_result['mv_to_pixel']:.1f} px/mV ({grid_result['h_spacing']:.1f} px/mm)")

    # Apply perspective correction
    corrected_preprocessed, corrected_original, updated_grid = \
        apply_grid_correction_to_pipeline(
            img_preprocessed, img_original, grid_result,
            margin=1, debug=False
        )

    # Detect rows
    rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)
    print(f"  Detected {len(rows)} rows")

    # Extract leads from rows 0-2 (not rhythm strip)
    leads = extract_all_leads(corrected_original, rows)
    print(f"  Extracted {len(leads)} leads from main rows")

    # Calculate samples per segment (2.5 seconds)
    segment_duration = 2.5  # seconds
    samples_per_segment = int(fs * segment_duration)

    print(f"  Samples per segment: {samples_per_segment}")

    # Initialize output array for each lead
    lead_outputs = {}
    for segment_idx, lead_names in TIME_SEGMENTS.items():
        for lead_name in lead_names:
            lead_outputs[lead_name] = np.full(sig_len, np.nan)

    # Extract each lead and place in correct time position
    for lead_name, lead_data in leads.items():
        # Find which time segment this lead belongs to
        segment_idx = None
        for seg, names in TIME_SEGMENTS.items():
            if lead_name in names:
                segment_idx = seg
                break

        if segment_idx is None:
            print(f"  Warning: {lead_name} not found in time segments")
            continue

        # Extract signal (target length = samples_per_segment)
        signal = extract_lead_signal(lead_data, updated_grid,
                                     target_samples=samples_per_segment)

        # Calculate time indices for this segment
        start_idx = segment_idx * samples_per_segment
        end_idx = start_idx + len(signal)

        # Handle edge case where signal might be slightly longer
        if end_idx > sig_len:
            signal = signal[:sig_len - start_idx]
            end_idx = sig_len

        # Place signal in correct position
        lead_outputs[lead_name][start_idx:end_idx] = signal

        print(f"  {lead_name:4s}: segment {segment_idx} → indices [{start_idx}:{end_idx}]")

    # Convert to submission format
    rows = []
    for lead_name, signal in lead_outputs.items():
        for time_idx, amplitude in enumerate(signal):
            if not np.isnan(amplitude):
                id_str = f"{record_id}_{time_idx}_{lead_name}"
                rows.append({'id': id_str, 'value': float(amplitude)})

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("="*80)
    print("ECG EXTRACTION WITH TIME ALIGNMENT")
    print("="*80)

    # Load metadata
    train_meta = pd.read_csv("data/train.csv")

    # Test on one record
    test_record = "1457768453"
    test_variant = "0001"  # Use cleanest image

    # Get metadata
    meta = train_meta[train_meta['id'] == int(test_record)]
    if len(meta) == 0:
        print(f"Error: Record {test_record} not found in train.csv")
        sys.exit(1)

    fs = int(meta['fs'].values[0])
    sig_len = int(meta['sig_len'].values[0])

    print(f"\nRecord: {test_record}")
    print(f"  Sampling frequency: {fs} Hz")
    print(f"  Signal length: {sig_len} samples ({sig_len/fs:.1f}s)")
    print("-"*80)

    # Extract ECG
    img_path = f"data/train/{test_record}/{test_record}-{test_variant}.png"
    result_df = extract_full_ecg(img_path, test_record, fs, sig_len)

    # Save submission
    output_path = f"outputs/submission_{test_record}.csv"
    result_df.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    print(f"  Total entries: {len(result_df)}")

    # Compare with ground truth
    print("\nComparison with ground truth:")
    gt_path = f"data/train/{test_record}/{test_record}.csv"
    gt_df = pd.read_csv(gt_path)

    for lead_name in ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
        # Extract our prediction
        pred_data = result_df[result_df['id'].str.endswith(f"_{lead_name}")]
        if len(pred_data) == 0:
            continue

        # Sort by time index
        pred_data = pred_data.copy()
        pred_data['time_idx'] = pred_data['id'].str.split('_').str[1].astype(int)
        pred_data = pred_data.sort_values('time_idx')

        pred_values = pred_data['value'].values
        pred_indices = pred_data['time_idx'].values

        # Get ground truth
        gt_values = gt_df[lead_name].dropna().values
        gt_indices = np.where(gt_df[lead_name].notna())[0]

        if len(gt_values) > 0 and len(pred_values) > 0:
            # Calculate metrics on overlapping indices
            overlap_start = max(pred_indices[0], gt_indices[0])
            overlap_end = min(pred_indices[-1], gt_indices[-1])

            if overlap_end >= overlap_start:
                # Extract overlapping portions
                pred_mask = (pred_indices >= overlap_start) & (pred_indices <= overlap_end)
                gt_mask = (gt_indices >= overlap_start) & (gt_indices <= overlap_end)

                pred_overlap = pred_values[pred_mask]
                gt_overlap = gt_values[gt_mask]

                min_len = min(len(pred_overlap), len(gt_overlap))
                if min_len > 0:
                    pred_overlap = pred_overlap[:min_len]
                    gt_overlap = gt_overlap[:min_len]

                    correlation = np.corrcoef(pred_overlap, gt_overlap)[0, 1]
                    rmse = np.sqrt(np.mean((pred_overlap - gt_overlap) ** 2))

                    print(f"  {lead_name:4s}: {len(pred_values):4d} samples, "
                          f"corr={correlation:.3f}, RMSE={rmse:.4f} mV")

    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)
