#!/usr/bin/env python3
"""
Investigate what we're FILTERING OUT with the text detection
Are we accidentally removing rapid spikes?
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
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline

# Load data
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

px_per_mm = 7.895
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_i = leads[0]
lead_image = lead_i['image']

baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

height, width = lead_image.shape[:2]

print("=" * 70)
print("ANALYZING FILTERED COLUMNS (>20 pixels)")
print("=" * 70)
print()

# Collect all columns and their pixel counts
all_columns = []
filtered_columns = []
kept_columns = []

for col in range(width):
    column_bgr = lead_image[:, col, :]
    b = column_bgr[:, 0]
    g = column_bgr[:, 1]
    r = column_bgr[:, 2]
    black_mask = (r < 40) & (g < 40) & (b < 40)

    if np.any(black_mask):
        black_positions = np.where(black_mask)[0]
        num_pixels = len(black_positions)

        all_columns.append((col, num_pixels, black_positions))

        if num_pixels > 20:
            filtered_columns.append((col, num_pixels, black_positions))
        else:
            kept_columns.append((col, num_pixels, black_positions))

print(f"Total columns with pixels: {len(all_columns)}")
print(f"Filtered (>20 pixels):     {len(filtered_columns)} ({100*len(filtered_columns)/len(all_columns):.1f}%)")
print(f"Kept (≤20 pixels):         {len(kept_columns)} ({100*len(kept_columns)/len(all_columns):.1f}%)")
print()

if len(filtered_columns) > 0:
    print(f"FILTERED COLUMNS DETAILS:")
    print(f"{'Column':<8} {'Pixels':<8} {'Y Range':<20} {'Spread':<8} {'Type?'}")
    print("-" * 60)

    for col, num_pixels, positions in filtered_columns[:20]:  # Show first 20
        y_min, y_max = np.min(positions), np.max(positions)
        spread = y_max - y_min

        # Try to guess what it is
        if col < 50:
            guess = "Cal pulse?"
        elif spread < 10:
            guess = "Thick trace?"
        else:
            guess = "Text / vertical segment?"

        print(f"{col:<8} {num_pixels:<8} [{y_min:3d}, {y_max:3d}] ({spread:3d}px) {spread:<8} {guess}")

    if len(filtered_columns) > 20:
        print(f"... and {len(filtered_columns) - 20} more")
    print()

# Visualize what we're filtering
if len(filtered_columns) > 0:
    fig, axes = plt.subplots(3, 1, figsize=(18, 12))

    # 1. Show the full lead with filtered columns highlighted
    ax = axes[0]
    ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))

    # Mark filtered columns in red
    for col, num_pixels, positions in filtered_columns:
        ax.axvline(col, color='red', alpha=0.3, linewidth=2)

    ax.axhline(baseline_y, color='yellow', linewidth=2, linestyle='--', label='Baseline')
    ax.set_title(f'Lead I with FILTERED columns (red bars) - {len(filtered_columns)} columns removed',
                 fontweight='bold', fontsize=14)
    ax.legend()
    ax.set_xlabel('X (pixels)')

    # 2. Histogram of pixel counts
    ax = axes[1]
    all_counts = [num for _, num, _ in all_columns]
    ax.hist(all_counts, bins=50, alpha=0.7, edgecolor='black')
    ax.axvline(20, color='red', linewidth=3, linestyle='--', label='Filter threshold (>20)')
    ax.set_xlabel('Number of pixels per column')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Pixel Counts (Red line = filter threshold)', fontweight='bold', fontsize=12)
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # 3. Zoom in on a few filtered columns to see what they are
    ax = axes[2]

    # Pick 5 filtered columns spread across the image
    num_examples = min(5, len(filtered_columns))
    for i in range(num_examples):
        idx = i * len(filtered_columns) // num_examples
        col, num_pixels, positions = filtered_columns[idx]

        # Extract small window around this column
        window_start = max(0, col - 10)
        window_end = min(width, col + 11)
        window_img = lead_image[:, window_start:window_end]

        # Place side by side
        ax_pos = i / num_examples
        ax_width = 1 / num_examples - 0.01

        sub_ax = fig.add_axes([0.1 + ax_pos * 0.8, 0.05, ax_width * 0.8, 0.25])
        sub_ax.imshow(cv2.cvtColor(window_img, cv2.COLOR_BGR2RGB))
        sub_ax.axvline(col - window_start, color='red', linewidth=2, linestyle='--')
        sub_ax.axhline(baseline_y, color='yellow', linewidth=1, linestyle='--', alpha=0.7)
        sub_ax.set_title(f'Col {col}\n({num_pixels}px)', fontsize=10)
        sub_ax.set_xticks([])
        sub_ax.set_yticks([])

    axes[2].axis('off')

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35)
    plt.savefig('outputs/filtered_columns_analysis.png', dpi=150, bbox_inches='tight')
    print("Saved: outputs/filtered_columns_analysis.png")
    print()

print("=" * 70)
print("CONCLUSION:")
print("=" * 70)

# Analyze filtered columns - are they text or spikes?
if len(filtered_columns) > 0:
    # Text is usually at the start (column < 50) or has many consecutive filtered columns
    text_count = sum(1 for col, _, _ in filtered_columns if col < 50)

    # Vertical segments (spikes) would be isolated single columns with >20 pixels
    # Check for isolated filtered columns
    filtered_cols_nums = sorted([col for col, _, _ in filtered_columns])
    isolated = []
    for i, col in enumerate(filtered_cols_nums):
        is_isolated = True
        # Check if prev/next columns are also filtered
        if i > 0 and filtered_cols_nums[i-1] == col - 1:
            is_isolated = False
        if i < len(filtered_cols_nums) - 1 and filtered_cols_nums[i+1] == col + 1:
            is_isolated = False
        if is_isolated:
            isolated.append(col)

    print(f"Text labels (col < 50):         {text_count}")
    print(f"Isolated columns (potential spikes): {len(isolated)}")
    print()

    if len(isolated) > 0:
        print(f"⚠️  WARNING: {len(isolated)} isolated columns with >20 pixels detected!")
        print(f"   These could be RAPID SPIKES we're filtering out!")
        print(f"   Columns: {isolated[:10]}" + ("..." if len(isolated) > 10 else ""))
else:
    print("No columns filtered - threshold may be fine")
