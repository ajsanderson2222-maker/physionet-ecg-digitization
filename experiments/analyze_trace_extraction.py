#!/usr/bin/env python3
"""
Analyze trace extraction issues - why peaks are flat and amplitude is low
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from signal_extractor import find_baseline
from calibration_pulse_detector import crop_lead_after_pulse

# Load and process
test_record = "1457768453"
img_original = cv2.imread(f"data/train/{test_record}/{test_record}-0001.png")
img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

corrected_preprocessed, corrected_original, updated_grid = \
    apply_grid_correction_to_pipeline(img_preprocessed, img_original, grid_result, margin=1, debug=False)

rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)
row_1 = rows[1]
leads = split_row_into_leads(row_1, corrected_original)
lead_ii = leads[0]  # Lead II

lead_image = lead_ii['image']
baseline_y = find_baseline(lead_image)

# Skip calibration pulse
lead_image_cropped, pulse_offset = crop_lead_after_pulse(lead_image, baseline_y, debug=False)
if pulse_offset > 0:
    baseline_y = find_baseline(lead_image_cropped)
    lead_image = lead_image_cropped

# Convert to grayscale
gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
height, width = gray.shape

print("="*80)
print("TRACE EXTRACTION ANALYSIS")
print("="*80)

print(f"\nLead image: {width}×{height}")
print(f"Baseline: y={baseline_y:.1f}")
print(f"Grid: {updated_grid['pixels_per_mm']:.1f} px/mm")

# Analyze a specific column with a sharp peak (around first R-wave)
# Find first major peak
peak_column = 50  # Approximate location of first R-wave

print(f"\nAnalyzing column {peak_column}:")
column = gray[:, peak_column]

# Find all dark pixels
dark_threshold = 230
dark_mask = column < dark_threshold
dark_pixels = np.where(dark_mask)[0]

if len(dark_pixels) > 0:
    print(f"  Dark pixels: {len(dark_pixels)} pixels")
    print(f"  Y range: [{dark_pixels.min()}, {dark_pixels.max()}]")
    print(f"  Span: {dark_pixels.max() - dark_pixels.min()} pixels")

    # Current method: darkest pixel closest to baseline
    dark_values = column[dark_mask]
    distances_to_baseline = np.abs(dark_pixels - baseline_y)
    weights = (255 - dark_values) / (1 + distances_to_baseline * 0.1)
    best_idx = np.argmax(weights)
    current_y = dark_pixels[best_idx]

    print(f"\n  Current method (darkest near baseline): y={current_y}")
    print(f"  Distance from baseline: {baseline_y - current_y:.1f} pixels")

    # Alternative: median of all dark pixels (center of trace)
    median_y = np.median(dark_pixels)
    print(f"\n  Alternative (median of trace): y={median_y:.1f}")
    print(f"  Distance from baseline: {baseline_y - median_y:.1f} pixels")

    # Alternative: darkest pixel (peak of trace)
    darkest_y = dark_pixels[np.argmin(column[dark_mask])]
    print(f"\n  Alternative (darkest pixel): y={darkest_y:.1f}")
    print(f"  Distance from baseline: {baseline_y - darkest_y:.1f} pixels")

# Analyze trace thickness across width
print(f"\nTrace thickness analysis:")
trace_widths = []
for col in range(0, width, 10):  # Sample every 10 pixels
    column = gray[:, col]
    dark_mask = column < dark_threshold
    if np.any(dark_mask):
        dark_pixels = np.where(dark_mask)[0]
        if len(dark_pixels) > 0:
            span = dark_pixels.max() - dark_pixels.min()
            trace_widths.append(span)

if trace_widths:
    print(f"  Min thickness: {min(trace_widths)} pixels")
    print(f"  Max thickness: {max(trace_widths)} pixels")
    print(f"  Median thickness: {np.median(trace_widths):.1f} pixels")
    print(f"  Mean thickness: {np.mean(trace_widths):.1f} pixels")

# Check actual peak height in image (measure in pixels)
print(f"\nPeak measurement (first R-wave):")
# Find the actual peak region
peak_region = gray[:, 45:55]  # Around first R-wave
peak_dark = peak_region < dark_threshold

if np.any(peak_dark):
    # Find extreme points
    peak_coords = np.where(peak_dark)
    peak_top = peak_coords[0].min()
    peak_bottom = peak_coords[0].max()

    print(f"  Peak top: y={peak_top}")
    print(f"  Peak bottom: y={peak_bottom}")
    print(f"  Peak height: {peak_bottom - peak_top} pixels")
    print(f"  Distance from baseline to peak: {baseline_y - peak_top:.1f} pixels")

    # Convert to mm and mV
    px_per_mm = updated_grid['pixels_per_mm']
    peak_height_px = baseline_y - peak_top
    peak_height_mm = peak_height_px / px_per_mm
    peak_height_mv = peak_height_mm * 0.1  # 1mm = 0.1mV vertically

    print(f"\n  In physical units:")
    print(f"    {peak_height_px:.1f} pixels / {px_per_mm:.1f} px/mm = {peak_height_mm:.2f} mm")
    print(f"    {peak_height_mm:.2f} mm × 0.1 mV/mm = {peak_height_mv:.3f} mV")

    # User says they see ~6mm which should be 0.6mV
    print(f"\n  User observation: ~6mm visible = ~0.6mV expected")
    print(f"  Our measurement: {peak_height_mm:.2f}mm = {peak_height_mv:.3f}mV")

    if peak_height_mv < 0.5:
        print(f"  ⚠ We're measuring significantly less!")

# Visualize the extraction method
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1. Lead image with baseline
ax1 = axes[0, 0]
ax1.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax1.axhline(y=baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
ax1.axvline(x=peak_column, color='yellow', linewidth=1, alpha=0.7, label=f'Column {peak_column}')
ax1.set_title('Lead Image', fontweight='bold')
ax1.legend()
ax1.set_xlim(0, 150)

# 2. Zoom on peak region
ax2 = axes[0, 1]
peak_region_img = lead_image[:, 40:60]
ax2.imshow(cv2.cvtColor(peak_region_img, cv2.COLOR_BGR2RGB))
ax2.axhline(y=baseline_y, color='red', linewidth=1, linestyle='--')
ax2.set_title('Zoomed Peak Region (cols 40-60)', fontweight='bold')

# 3. Column intensity profile
ax3 = axes[1, 0]
ax3.plot(column, range(len(column)), 'b-', linewidth=1)
ax3.axhline(y=baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')
if len(dark_pixels) > 0:
    ax3.scatter(column[dark_mask], dark_pixels, c='orange', s=20, label='Dark pixels', zorder=5)
    ax3.axhline(y=current_y, color='green', linewidth=2, label='Current method')
    ax3.axhline(y=median_y, color='purple', linewidth=2, label='Median method')
ax3.set_ylim(height, 0)  # Flip Y axis
ax3.set_xlabel('Pixel Intensity')
ax3.set_ylabel('Y Position')
ax3.set_title(f'Column {peak_column} Intensity Profile', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4. Trace thickness distribution
ax4 = axes[1, 1]
if trace_widths:
    ax4.hist(trace_widths, bins=20, edgecolor='black')
    ax4.axvline(x=np.median(trace_widths), color='red', linewidth=2, linestyle='--',
                label=f'Median: {np.median(trace_widths):.1f}px')
    ax4.set_xlabel('Trace Thickness (pixels)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Trace Thickness Distribution', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/trace_analysis.png', dpi=150, bbox_inches='tight')
print(f"\nSaved: outputs/trace_analysis.png")

print("\n" + "="*80)
