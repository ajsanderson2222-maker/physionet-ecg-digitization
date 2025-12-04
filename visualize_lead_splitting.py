#!/usr/bin/env python3
"""
Visualize how we're splitting the row into leads
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import extract_signal_column_min, find_baseline
from calibration_pulse_detector import detect_calibration_pulse_robust, extract_baseline_from_pulse

img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

row_0 = rows[0]
row_image = img[row_0['y_start']:row_0['y_end'], row_0['x_start']:row_0['x_end']]

px_per_mm = grid_result['pixels_per_mm']
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)

print(f"Row 0 dimensions: {row_image.shape}")
print(f"Pixels per mm: {px_per_mm}")
print()

# Extract signals for each lead
lead_signals = []
for lead in leads:
    lead_img = lead['image']
    baseline_y = extract_baseline_from_pulse(lead_img)
    if baseline_y < 0:
        baseline_y = find_baseline(lead_img)

    signal = extract_signal_column_min(lead_img, baseline_y)

    # Detect calibration pulse
    pulse_end = detect_calibration_pulse_robust(lead_img, baseline_y, debug=False)

    lead_signals.append({
        'lead_name': lead['lead_name'],
        'x_start': lead['x_start'] - row_0['x_start'],
        'x_end': lead['x_end'] - row_0['x_start'],
        'width': lead_img.shape[1],
        'signal': signal,
        'baseline_y': baseline_y,
        'pulse_end': pulse_end
    })

    print(f"{lead['lead_name']:4s}: x={lead['x_start'] - row_0['x_start']:4d} to {lead['x_end'] - row_0['x_start']:4d} ({lead_img.shape[1]:3d} px)")
    print(f"      Calibration pulse ends at: {pulse_end} px")
    print(f"      ECG data: {lead_img.shape[1] - pulse_end} px = {(lead_img.shape[1] - pulse_end) / px_per_mm:.1f} mm = {(lead_img.shape[1] - pulse_end) / px_per_mm / 25:.3f} s")

# Create visualization
fig = plt.figure(figsize=(20, 16))

# 1. Full row image with split boundaries
ax1 = plt.subplot(3, 1, 1)
ax1.imshow(cv2.cvtColor(row_image, cv2.COLOR_BGR2RGB))
ax1.set_title('Row 0 - Full View with Lead Boundaries', fontweight='bold', fontsize=14)

colors = ['red', 'blue', 'green', 'orange']
for i, ls in enumerate(lead_signals):
    color = colors[i]
    ax1.axvline(ls['x_start'], color=color, linewidth=3, linestyle='--', label=f"{ls['lead_name']} start")
    ax1.axvline(ls['x_end'], color=color, linewidth=3, linestyle='--', alpha=0.7)

    # Mark calibration pulse end
    cal_end_abs = ls['x_start'] + ls['pulse_end']
    ax1.axvline(cal_end_abs, color=color, linewidth=2, linestyle=':', label=f"{ls['lead_name']} cal end")

    # Add text label
    mid_x = (ls['x_start'] + ls['x_end']) // 2
    ax1.text(mid_x, 50, ls['lead_name'], fontsize=12, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))

ax1.legend(loc='upper right', fontsize=8, ncol=4)
ax1.set_xlabel('X (pixels)')
ax1.set_xlim(0, row_image.shape[1])

# 2. Individual lead images with boundaries
ax2 = plt.subplot(3, 4, 5)
for i, ls in enumerate(lead_signals):
    ax = plt.subplot(3, 4, 5 + i)
    lead_img = leads[i]['image']
    ax.imshow(cv2.cvtColor(lead_img, cv2.COLOR_BGR2RGB))
    ax.axhline(ls['baseline_y'], color='red', linewidth=2, linestyle='--')
    ax.axvline(ls['pulse_end'], color='yellow', linewidth=2, linestyle=':')

    signal_cropped_len = len(ls['signal']) - ls['pulse_end']
    duration_s = signal_cropped_len / px_per_mm / 25

    ax.set_title(f"{ls['lead_name']}: {ls['width']}px total\nCal:{ls['pulse_end']}px | ECG:{signal_cropped_len}px ({duration_s:.2f}s)",
                 fontweight='bold', fontsize=10)
    ax.set_xlabel('X (pixels)', fontsize=8)

# 3. Signal traces
for i, ls in enumerate(lead_signals):
    ax = plt.subplot(3, 4, 9 + i)
    ax.plot(ls['signal'], 'b-', linewidth=1)
    ax.axhline(0, color='red', linewidth=1, linestyle='--')
    ax.axvline(ls['pulse_end'], color='yellow', linewidth=2, linestyle=':', label=f"Cal end={ls['pulse_end']}")
    ax.set_title(f"{ls['lead_name']} Signal Trace", fontweight='bold', fontsize=10)
    ax.set_xlabel('X (pixels)', fontsize=8)
    ax.set_ylabel('Amplitude (px)', fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/lead_splitting_analysis.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/lead_splitting_analysis.png")

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
total_ecg_pixels = sum(len(ls['signal']) - ls['pulse_end'] for ls in lead_signals)
avg_ecg_pixels = total_ecg_pixels / len(lead_signals)
avg_duration_s = avg_ecg_pixels / px_per_mm / 25

print(f"Average ECG data per lead: {avg_ecg_pixels:.0f} pixels = {avg_ecg_pixels/px_per_mm:.1f} mm = {avg_duration_s:.3f} s")
print(f"Expected: 500 pixels = 62.5 mm = 2.500 s")
print(f"Deficit: {500 - avg_ecg_pixels:.0f} pixels = {62.5 - avg_ecg_pixels/px_per_mm:.1f} mm = {2.5 - avg_duration_s:.3f} s")
print(f"\nThis suggests we're missing {(500 - avg_ecg_pixels) / 500 * 100:.1f}% of the expected ECG data")
