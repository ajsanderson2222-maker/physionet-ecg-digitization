#!/usr/bin/env python3
"""
More robust calibration pulse measurement
Directly measure the full rectangular pulse region
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

# Extract first row
row_0 = rows[0]
row_image = img[row_0['y_start']:row_0['y_end'], row_0['x_start']:row_0['x_end']]

print("=" * 70)
print("ROBUST CALIBRATION PULSE MEASUREMENT")
print("=" * 70)

# Extract a generous region around the first calibration pulse
# Should be around x=80-120 based on 10mm margin
pulse_region = row_image[:, 50:150]  # 100 pixel window

# Convert to grayscale and get trace
gray = cv2.cvtColor(pulse_region, cv2.COLOR_BGR2GRAY)
height, width = pulse_region.shape[:2]

# Extract black trace (ECG signal) for each column
trace_positions = []
for col in range(width):
    column_bgr = pulse_region[:, col, :]
    b, g, r = column_bgr[:, 0], column_bgr[:, 1], column_bgr[:, 2]
    black_mask = (r < 80) & (g < 80) & (b < 80)

    if np.any(black_mask):
        trace_positions.append(np.median(np.where(black_mask)[0]))
    else:
        trace_positions.append(np.nan)

trace_positions = np.array(trace_positions)

# Fill NaN
valid = ~np.isnan(trace_positions)
if np.sum(valid) >= 2:
    trace_positions[~valid] = np.interp(
        np.where(~valid)[0],
        np.where(valid)[0],
        trace_positions[valid]
    )

# Find baseline (most common Y position)
from scipy.stats import mode
baseline_y = np.median(trace_positions)

# Convert to amplitude (positive = above baseline)
amplitude = baseline_y - trace_positions

print(f"Baseline Y: {baseline_y:.1f}")
print(f"Amplitude range: [{amplitude.min():.1f}, {amplitude.max():.1f}] pixels")
print()

# The calibration pulse should be the highest sustained amplitude region
# Method: find where amplitude stays high for a continuous region

# Smooth amplitude to reduce noise
from scipy.ndimage import gaussian_filter1d
amplitude_smooth = gaussian_filter1d(amplitude, sigma=1.5)

# Find the pulse: where does amplitude exceed 80% of maximum for a sustained period?
max_amp = np.max(amplitude_smooth)
threshold = max_amp * 0.7  # 70% of max

high_regions = amplitude_smooth > threshold

# Find continuous high regions
regions = []
in_region = False
region_start = None

for i in range(len(high_regions)):
    if high_regions[i] and not in_region:
        in_region = True
        region_start = i
    elif not high_regions[i] and in_region:
        in_region = False
        regions.append((region_start, i-1))

if in_region:
    regions.append((region_start, len(high_regions)-1))

print(f"Found {len(regions)} high-amplitude regions")

# Take the widest region (should be the pulse)
if len(regions) > 0:
    widths = [(end - start) for start, end in regions]
    pulse_idx = np.argmax(widths)
    pulse_start, pulse_end = regions[pulse_idx]

    print(f"Largest region: x={pulse_start} to x={pulse_end}")

    # Measure pulse dimensions
    pulse_width_px = pulse_end - pulse_start + 1
    pulse_height_px = np.max(amplitude_smooth[pulse_start:pulse_end+1])

    print(f"Pulse width:  {pulse_width_px} pixels")
    print(f"Pulse height: {pulse_height_px:.1f} pixels")
    print()

    # Expected dimensions
    print("Expected dimensions:")
    print("  Width:  5mm @ 25mm/s")
    print("  Height: 10mm (1mV)")
    print()

    # Calculate px/mm
    px_per_mm_horizontal = pulse_width_px / 5.0
    px_per_mm_vertical = pulse_height_px / 10.0

    print("Calculated calibration:")
    print(f"  Horizontal: {px_per_mm_horizontal:.6f} px/mm")
    print(f"  Vertical:   {px_per_mm_vertical:.6f} px/mm")
    print()

    print("=" * 70)
    print("COMPARISON:")
    print(f"  Theoretical (2200/280):      7.857143 px/mm")
    print(f"  Grid measurement:            7.874000 px/mm")
    print(f"  Cal pulse (horizontal):      {px_per_mm_horizontal:.6f} px/mm")
    print(f"  Cal pulse (vertical):        {px_per_mm_vertical:.6f} px/mm")
    print(f"  Optimal from correlation:    7.895000 px/mm")
    print("=" * 70)

    # Create detailed visualization
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))

    # 1. Show the pulse region image
    ax = axes[0]
    ax.imshow(cv2.cvtColor(pulse_region, cv2.COLOR_BGR2RGB))
    ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label=f'Baseline y={baseline_y:.1f}')
    ax.axvline(pulse_start, color='yellow', linewidth=2, linestyle='--', label='Pulse start')
    ax.axvline(pulse_end, color='orange', linewidth=2, linestyle='--', label='Pulse end')
    ax.set_title('Calibration Pulse Region', fontweight='bold', fontsize=14)
    ax.legend()
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')

    # 2. Show amplitude trace
    ax = axes[1]
    ax.plot(amplitude, 'b-', linewidth=1, alpha=0.5, label='Raw amplitude')
    ax.plot(amplitude_smooth, 'b-', linewidth=2, label='Smoothed amplitude')
    ax.axhline(0, color='red', linewidth=1, linestyle='--', alpha=0.3)
    ax.axhline(threshold, color='green', linewidth=1, linestyle='--', alpha=0.5, label=f'Threshold ({threshold:.1f}px)')
    ax.axvline(pulse_start, color='yellow', linewidth=2, linestyle='--')
    ax.axvline(pulse_end, color='orange', linewidth=2, linestyle='--')
    ax.fill_between(range(pulse_start, pulse_end+1),
                      0, amplitude_smooth[pulse_start:pulse_end+1],
                      alpha=0.3, color='yellow', label='Detected pulse')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Amplitude (pixels)')
    ax.set_title('Amplitude Trace', fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Show measurements
    ax = axes[2]
    ax.axis('off')

    text = f"""
CALIBRATION PULSE MEASUREMENTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Detected Pulse Dimensions:
  Width:  {pulse_width_px} pixels  (Expected: 5mm)
  Height: {pulse_height_px:.1f} pixels  (Expected: 10mm)

Derived Calibration:
  Horizontal: {px_per_mm_horizontal:.6f} px/mm
  Vertical:   {px_per_mm_vertical:.6f} px/mm

Comparison:
  Theoretical:    7.857143 px/mm
  Grid measured:  7.874000 px/mm
  Cal pulse (H):  {px_per_mm_horizontal:.6f} px/mm
  Optimal:        7.895000 px/mm

Difference from optimal: {abs(px_per_mm_horizontal - 7.895):.6f} px/mm ({abs(px_per_mm_horizontal - 7.895)/7.895*100:.2f}%)
"""
    ax.text(0.1, 0.5, text, fontsize=12, verticalalignment='center',
            fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.tight_layout()
    plt.savefig('outputs/calibration_pulse_robust.png', dpi=150, bbox_inches='tight')
    print("\nSaved: outputs/calibration_pulse_robust.png")

else:
    print("No high-amplitude regions detected!")
