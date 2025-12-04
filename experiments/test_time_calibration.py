#!/usr/bin/env python3
"""
Test proper time calibration
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from scipy import interpolate

# Load test data
test_record = "1457768453"
gt_df = pd.read_csv(f"data/train/{test_record}/{test_record}.csv")
train_meta = pd.read_csv("data/train.csv")

meta = train_meta[train_meta['id'] == int(test_record)]
fs = int(meta['fs'].values[0])
sig_len = int(meta['sig_len'].values[0])

print("="*80)
print("TIME CALIBRATION ANALYSIS")
print("="*80)

print(f"\nRecord: {test_record}")
print(f"  Sampling frequency: {fs} Hz")
print(f"  Total duration: {sig_len/fs:.1f} seconds")
print(f"  Total samples: {sig_len}")

# Calculate samples per 2.5s segment
segment_duration = 2.5
samples_per_segment = int(fs * segment_duration)
print(f"\n2.5s segment = {samples_per_segment} samples")

# Check Lead II data distribution
lead_ii_data = gt_df['II'].dropna()
print(f"\nLead II ground truth:")
print(f"  Total samples: {len(lead_ii_data)}")
print(f"  Duration: {len(lead_ii_data)/fs:.2f} seconds")

# Check where different leads have data
print(f"\nGround truth data coverage:")
for lead in ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
    non_nan = gt_df[lead].notna()
    if non_nan.any():
        indices = np.where(non_nan)[0]
        start_idx = indices[0]
        end_idx = indices[-1]
        count = len(indices)
        start_time = start_idx / fs
        end_time = end_idx / fs
        duration = count / fs
        print(f"  {lead:4s}: [{start_time:5.2f}s to {end_time:5.2f}s] = {duration:.2f}s ({count} samples)")

# Calculate expected pixel width for 2.5 seconds
# Grid calibration: 47 px/mV = 4.7 px/mm
# Paper speed: 25 mm/s
pixels_per_mm = 4.7
mm_per_second = 25
pixels_per_second = pixels_per_mm * mm_per_second

print(f"\nTime calibration:")
print(f"  Pixels per mm (from grid): {pixels_per_mm:.1f}")
print(f"  Paper speed: {mm_per_second} mm/s")
print(f"  Pixels per second: {pixels_per_second:.1f}")

expected_pixels_2_5s = pixels_per_second * 2.5
print(f"  Expected pixels for 2.5s: {expected_pixels_2_5s:.1f}")

# What if the grid calibration is different for time?
# Standard ECG: 1mm = 0.04s at 25mm/s
# So 25mm = 1 second
# If we count small grid boxes...

print(f"\n" + "="*80)
print("CONCLUSION")
print("="*80)
print(f"\nIf paper speed is 25 mm/s:")
print(f"  1 small box (1mm) = 0.04 seconds")
print(f"  5 small boxes (5mm) = 0.20 seconds")
print(f"  Expected width for 2.5s = {expected_pixels_2_5s:.0f} pixels")
print(f"\nWe should verify actual lead width in the image matches this.")

print("="*80)
