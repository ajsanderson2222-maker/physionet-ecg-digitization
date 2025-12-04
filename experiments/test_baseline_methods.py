#!/usr/bin/env python3
"""
Test different baseline detection methods
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from scipy import signal, stats
import matplotlib.pyplot as plt
from pathlib import Path

from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_improved import detect_grid_robust_improved
from grid_perspective_correction import apply_grid_correction_to_pipeline
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads


def method1_histogram_mode(lead_image: np.ndarray) -> float:
    """
    Method 1: Find most common Y-position (statistical mode)

    The baseline is where the signal spends most time between heartbeats
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # For each column, find dark pixels (ECG trace)
    y_positions = []
    for col in range(width):
        column = gray[:, col]
        dark_mask = column < 230
        if np.any(dark_mask):
            # Get all dark pixel positions
            dark_y = np.where(dark_mask)[0]
            y_positions.extend(dark_y.tolist())

    if len(y_positions) == 0:
        return height / 2.0

    # Create histogram of Y positions
    hist, bins = np.histogram(y_positions, bins=height)

    # Find the peak (most common Y position)
    baseline_y = bins[np.argmax(hist)]

    return baseline_y


def method2_median_position(lead_image: np.ndarray) -> float:
    """
    Method 2: Median Y-position of all signal pixels

    More robust to outliers than mean
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Collect all dark pixel Y positions
    y_positions = []
    for col in range(width):
        column = gray[:, col]
        dark_mask = column < 230
        if np.any(dark_mask):
            dark_y = np.where(dark_mask)[0]
            y_positions.extend(dark_y.tolist())

    if len(y_positions) == 0:
        return height / 2.0

    return np.median(y_positions)


def method3_flat_regions(lead_image: np.ndarray) -> float:
    """
    Method 3: Find flat/horizontal regions (isoelectric segments)

    Baseline is where signal is relatively flat between heartbeats
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # For each column, find the darkest pixel
    trace_y = np.zeros(width)
    for col in range(width):
        column = gray[:, col]
        dark_mask = column < 230
        if np.any(dark_mask):
            dark_positions = np.where(dark_mask)[0]
            # Use median of dark pixels (center of trace)
            trace_y[col] = np.median(dark_positions)
        else:
            trace_y[col] = np.nan

    # Fill NaN with interpolation
    valid_idx = ~np.isnan(trace_y)
    if np.sum(valid_idx) < 2:
        return height / 2.0

    trace_y[~valid_idx] = np.interp(
        np.where(~valid_idx)[0],
        np.where(valid_idx)[0],
        trace_y[valid_idx]
    )

    # Find flat regions (low variance in trace position)
    window_size = max(5, width // 20)
    trace_variance = np.array([
        np.var(trace_y[max(0, i-window_size):min(width, i+window_size)])
        for i in range(width)
    ])

    # Flat regions have low variance
    flat_threshold = np.percentile(trace_variance, 25)  # Bottom 25% variance
    flat_regions = trace_variance < flat_threshold

    if np.sum(flat_regions) == 0:
        return height / 2.0

    # Baseline is the median Y position in flat regions
    baseline_y = np.median(trace_y[flat_regions])

    return baseline_y


def method4_grid_aligned(lead_image: np.ndarray, grid_result: dict) -> float:
    """
    Method 4: Align with nearest grid line

    0mV often aligns with a major grid line
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Get horizontal grid lines (if available)
    h_lines = grid_result.get('h_lines', [])

    if len(h_lines) == 0:
        return height / 2.0

    # Find grid spacing
    if len(h_lines) > 1:
        grid_spacing = np.median(np.diff(sorted(h_lines)))
    else:
        grid_spacing = height / 10

    # Use the middle grid line as baseline candidate
    middle_y = height / 2.0

    # Find closest grid line to middle
    h_lines_sorted = sorted(h_lines)
    closest_line = min(h_lines_sorted, key=lambda y: abs(y - middle_y))

    return closest_line


def method5_horizontal_projection(lead_image: np.ndarray) -> float:
    """
    Method 5: Find strongest horizontal line (current method)

    Baseline often has a strong horizontal grid line
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height = gray.shape[0]

    # Horizontal projection: count dark pixels per row
    h_projection = np.sum(gray < 200, axis=1)

    # Smooth projection
    window_size = min(21, height // 10 * 2 + 1)
    if window_size >= 3:
        h_projection_smooth = signal.savgol_filter(h_projection, window_size, polyorder=2)
    else:
        h_projection_smooth = h_projection

    # Find peaks (horizontal lines)
    peaks, properties = signal.find_peaks(
        h_projection_smooth,
        prominence=np.std(h_projection_smooth) * 0.3,
        distance=height // 20
    )

    if len(peaks) == 0:
        return height / 2.0

    # Choose peak closest to middle
    middle_y = height / 2.0
    closest_peak = peaks[np.argmin(np.abs(peaks - middle_y))]

    return float(closest_peak)


if __name__ == "__main__":
    print("="*80)
    print("BASELINE DETECTION METHOD COMPARISON")
    print("="*80)

    # Load test image
    test_record = "4248012126"
    test_variant = "0001"

    img_path = f"data/train/{test_record}/{test_record}-{test_variant}.png"
    img_original = cv2.imread(img_path)

    # Process
    img_preprocessed = preprocess_degraded_aggressive(img_original.copy(), debug=False)
    grid_result = detect_grid_robust_improved(img_preprocessed, use_hough=True, debug=False)

    corrected_preprocessed, corrected_original, updated_grid = \
        apply_grid_correction_to_pipeline(
            img_preprocessed, img_original, grid_result,
            margin=1, debug=False
        )

    rows = detect_ecg_rows_by_waveform(corrected_original, updated_grid, debug=False)

    # Test on first row, second lead (aVR)
    test_row = rows[0]
    leads = split_row_into_leads(test_row, corrected_original)
    test_lead = leads[1]  # aVR
    lead_image = test_lead['image']

    print(f"\nTesting on Lead: {test_lead['lead_name']}")
    print(f"Image size: {lead_image.shape}")
    print("-"*80)

    # Test all methods
    methods = [
        ("Histogram Mode", method1_histogram_mode, {'lead_image': lead_image}),
        ("Median Position", method2_median_position, {'lead_image': lead_image}),
        ("Flat Regions", method3_flat_regions, {'lead_image': lead_image}),
        ("Grid Aligned", method4_grid_aligned, {'lead_image': lead_image, 'grid_result': updated_grid}),
        ("H-Projection", method5_horizontal_projection, {'lead_image': lead_image}),
    ]

    baselines = {}
    for method_name, method_func, kwargs in methods:
        baseline_y = method_func(**kwargs)
        baselines[method_name] = baseline_y
        print(f"{method_name:20s}: y = {baseline_y:.1f} ({baseline_y/lead_image.shape[0]*100:.1f}% from top)")

    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, (method_name, baseline_y) in enumerate(baselines.items()):
        ax = axes[idx]
        ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
        ax.axhline(y=baseline_y, color='red', linewidth=2, label=f'Baseline y={baseline_y:.1f}')
        ax.set_title(method_name, fontweight='bold')
        ax.legend()
        ax.axis('off')

    # Last subplot: comparison
    ax = axes[5]
    ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
    colors = ['red', 'blue', 'green', 'orange', 'purple']
    for (method_name, baseline_y), color in zip(baselines.items(), colors):
        ax.axhline(y=baseline_y, color=color, linewidth=1.5, alpha=0.7, label=method_name[:12])
    ax.set_title('All Methods', fontweight='bold')
    ax.legend(fontsize=8)
    ax.axis('off')

    plt.tight_layout()
    output_path = "outputs/baseline_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\nSaved visualization: {output_path}")

    # Statistics
    print(f"\nBaseline Statistics:")
    baseline_values = list(baselines.values())
    print(f"  Mean: {np.mean(baseline_values):.1f}")
    print(f"  Std:  {np.std(baseline_values):.1f}")
    print(f"  Range: {np.max(baseline_values) - np.min(baseline_values):.1f} pixels")

    print("\n" + "="*80)
