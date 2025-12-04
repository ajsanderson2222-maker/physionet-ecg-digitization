"""
Zero baseline detection for ECG signals
Identifies the reference voltage line (0 mV) for each lead
"""

import numpy as np
import cv2
from scipy import signal, stats
from typing import Tuple, List, Dict, Optional


def detect_lead_regions(image: np.ndarray, grid_result: dict,
                       debug: bool = False) -> List[Dict]:
    """
    Identify individual ECG lead regions based on standard 12-lead layout

    Standard layout (3×4 + 1 rhythm strip):
    Row 1: I, II, III
    Row 2: aVR, aVL, aVF
    Row 3: V1, V2, V3
    Row 4: V4, V5, V6
    Row 5: Rhythm strip (usually lead II, full width)

    Args:
        image: Preprocessed and rectified ECG image
        grid_result: Grid detection results with h_lines, v_lines
        debug: Print debug info

    Returns:
        List of lead region dictionaries with bounds and metadata
    """
    h_lines = np.array(grid_result.get('h_lines', []))
    v_lines = np.array(grid_result.get('v_lines', []))

    if len(h_lines) < 5 or len(v_lines) < 3:
        return []

    height, width = image.shape[:2]

    # Estimate grid structure
    # Typically: 3 columns for top 4 rows, then 1 full-width rhythm strip

    # Divide image into approximate regions
    # Top ~70% contains 4 rows × 3 columns = 12 leads
    # Bottom ~30% contains rhythm strip

    rhythm_strip_threshold = height * 0.7

    # Find horizontal dividers
    lead_h_lines = h_lines[h_lines < rhythm_strip_threshold]

    # Vertical dividers (3 columns)
    if len(v_lines) >= 4:
        # Take quartile positions
        v_dividers = [v_lines[0],
                     v_lines[len(v_lines)//3],
                     v_lines[2*len(v_lines)//3],
                     v_lines[-1]]
    else:
        # Fallback: divide evenly
        v_dividers = [0, width//3, 2*width//3, width]

    lead_names = [
        ['I', 'II', 'III'],
        ['aVR', 'aVL', 'aVF'],
        ['V1', 'V2', 'V3'],
        ['V4', 'V5', 'V6']
    ]

    regions = []

    # Process 4 rows × 3 columns
    if len(lead_h_lines) >= 5:
        row_dividers = [lead_h_lines[0],
                       lead_h_lines[len(lead_h_lines)//4],
                       lead_h_lines[len(lead_h_lines)//2],
                       lead_h_lines[3*len(lead_h_lines)//4],
                       lead_h_lines[-1]]
    else:
        # Fallback: divide evenly
        row_height = rhythm_strip_threshold / 4
        row_dividers = [i * row_height for i in range(5)]

    for row in range(4):
        for col in range(3):
            region = {
                'lead_name': lead_names[row][col],
                'y_start': int(row_dividers[row]),
                'y_end': int(row_dividers[row + 1]),
                'x_start': int(v_dividers[col]),
                'x_end': int(v_dividers[col + 1]),
                'is_rhythm_strip': False
            }
            regions.append(region)

    # Add rhythm strip
    rhythm_y_start = int(rhythm_strip_threshold)
    regions.append({
        'lead_name': 'II (rhythm)',
        'y_start': rhythm_y_start,
        'y_end': height,
        'x_start': 0,
        'x_end': width,
        'is_rhythm_strip': True
    })

    if debug:
        print(f"Detected {len(regions)} lead regions")
        print(f"  12 standard leads + 1 rhythm strip")
        print(f"  Grid: {len(h_lines)} H lines, {len(v_lines)} V lines")

    return regions


def detect_baseline_region(region_image: np.ndarray,
                           method: str = 'histogram',
                           debug: bool = False) -> Tuple[float, float]:
    """
    Detect the zero baseline within a single lead region

    Args:
        region_image: Cropped image of single lead
        method: Detection method ('histogram', 'mode', 'median')
        debug: Print debug info

    Returns:
        (baseline_y, confidence) - y-coordinate of baseline and confidence score
    """
    # Convert to grayscale if needed
    if len(region_image.shape) == 3:
        gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = region_image.copy()

    height, width = gray.shape

    if method == 'histogram':
        # Histogram method: baseline is where horizontal line segments are most frequent
        # This works because the baseline is a long horizontal line

        # Create horizontal projection (sum across rows)
        h_projection = np.sum(gray < 200, axis=1)  # Count dark pixels in each row

        # Smooth projection
        h_projection_smooth = signal.savgol_filter(h_projection,
                                                   window_length=min(51, len(h_projection)//2*2+1),
                                                   polyorder=3)

        # Find peaks (rows with many horizontal pixels)
        peaks, properties = signal.find_peaks(h_projection_smooth,
                                             prominence=np.std(h_projection_smooth) * 0.5,
                                             distance=height//20)

        if len(peaks) == 0:
            # Fallback to center
            baseline_y = height / 2
            confidence = 0.3
        else:
            # Choose the most prominent peak in the middle 60% of the region
            middle_start = height * 0.2
            middle_end = height * 0.8

            middle_peaks = peaks[(peaks > middle_start) & (peaks < middle_end)]

            if len(middle_peaks) > 0:
                # Choose most prominent
                middle_prominences = properties['prominences'][(peaks > middle_start) & (peaks < middle_end)]
                best_idx = np.argmax(middle_prominences)
                baseline_y = float(middle_peaks[best_idx])
                confidence = 0.8
            else:
                # Use most prominent overall
                baseline_y = float(peaks[np.argmax(properties['prominences'])])
                confidence = 0.6

    elif method == 'mode':
        # Mode method: most common y-coordinate of dark pixels
        # Works well when baseline is clearly visible

        # Find dark pixels (ECG signal)
        dark_pixels = np.where(gray < 200)
        y_coords = dark_pixels[0]

        if len(y_coords) == 0:
            baseline_y = height / 2
            confidence = 0.2
        else:
            # Calculate mode using histogram
            hist, bin_edges = np.histogram(y_coords, bins=height//2)
            mode_bin = np.argmax(hist)
            baseline_y = (bin_edges[mode_bin] + bin_edges[mode_bin + 1]) / 2
            confidence = 0.7

    elif method == 'median':
        # Median method: middle of signal range
        # Robust but less accurate

        # Sample columns and find median signal position
        sample_cols = np.linspace(width//10, 9*width//10, 20, dtype=int)
        medians = []

        for col in sample_cols:
            column = gray[:, col]
            dark_rows = np.where(column < 200)[0]

            if len(dark_rows) > 0:
                medians.append(np.median(dark_rows))

        if len(medians) > 0:
            baseline_y = float(np.median(medians))
            confidence = 0.6
        else:
            baseline_y = height / 2
            confidence = 0.3

    else:
        raise ValueError(f"Unknown method: {method}")

    if debug:
        print(f"  Baseline detected at y={baseline_y:.1f} (confidence={confidence:.2f})")

    return baseline_y, confidence


def detect_all_baselines(image: np.ndarray, grid_result: dict,
                         debug: bool = False) -> Dict:
    """
    Detect zero baseline for all ECG leads in the image

    Args:
        image: Preprocessed and rectified ECG image
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        Dictionary mapping lead names to baseline info
    """
    # Detect lead regions
    regions = detect_lead_regions(image, grid_result, debug=debug)

    if len(regions) == 0:
        if debug:
            print("Failed to detect lead regions")
        return {}

    # Detect baseline for each region
    baselines = {}

    for region in regions:
        lead_name = region['lead_name']
        y_start = region['y_start']
        y_end = region['y_end']
        x_start = region['x_start']
        x_end = region['x_end']

        # Extract region
        region_image = image[y_start:y_end, x_start:x_end]

        if region_image.size == 0:
            continue

        # Detect baseline (try histogram first, fallback to median)
        try:
            baseline_local, confidence = detect_baseline_region(region_image,
                                                               method='histogram',
                                                               debug=False)

            # Convert to global coordinates
            baseline_global = y_start + baseline_local

            baselines[lead_name] = {
                'baseline_y': baseline_global,
                'baseline_y_local': baseline_local,
                'confidence': confidence,
                'region_bounds': (y_start, y_end, x_start, x_end),
                'is_rhythm_strip': region['is_rhythm_strip']
            }

            if debug:
                print(f"{lead_name:12s}: baseline at y={baseline_global:.1f} "
                      f"(local={baseline_local:.1f}, conf={confidence:.2f})")

        except Exception as e:
            if debug:
                print(f"{lead_name:12s}: FAILED - {e}")
            continue

    if debug:
        print(f"\nSuccessfully detected baselines for {len(baselines)}/{len(regions)} leads")

    return baselines


def visualize_baselines(image: np.ndarray, baselines: Dict,
                       save_path: str, max_size_mb: float = 4.0):
    """
    Create visualization showing detected baselines on the ECG image

    Args:
        image: Original ECG image
        baselines: Baseline detection results
        save_path: Path to save visualization
        max_size_mb: Maximum file size in MB
    """
    import matplotlib.pyplot as plt

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))

    # Show image
    if len(image.shape) == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap='gray')

    # Draw baselines
    colors = plt.cm.rainbow(np.linspace(0, 1, len(baselines)))

    for (lead_name, baseline_info), color in zip(baselines.items(), colors):
        y = baseline_info['baseline_y']
        y_start, y_end, x_start, x_end = baseline_info['region_bounds']
        confidence = baseline_info['confidence']

        # Draw baseline
        ax.plot([x_start, x_end], [y, y], color=color, linewidth=2, alpha=0.8)

        # Draw region boundary
        rect = plt.Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                            fill=False, edgecolor=color, linewidth=1, linestyle='--', alpha=0.5)
        ax.add_patch(rect)

        # Label
        ax.text(x_start + 10, y - 10, f"{lead_name} (conf={confidence:.2f})",
               color=color, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    ax.set_title(f"Zero Baseline Detection - {len(baselines)} leads", fontsize=16)
    ax.axis('off')

    plt.tight_layout()

    # Save with appropriate DPI
    dpi = 100
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()

    # Check file size and resize if needed
    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)

    if file_size_mb > max_size_mb:
        dpi = int(dpi * (max_size_mb / file_size_mb) * 0.9)

        fig, ax = plt.subplots(1, 1, figsize=(20, 12))

        if len(image.shape) == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image, cmap='gray')

        for (lead_name, baseline_info), color in zip(baselines.items(), colors):
            y = baseline_info['baseline_y']
            y_start, y_end, x_start, x_end = baseline_info['region_bounds']
            ax.plot([x_start, x_end], [y, y], color=color, linewidth=2, alpha=0.8)

            rect = plt.Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                                fill=False, edgecolor=color, linewidth=1, linestyle='--', alpha=0.5)
            ax.add_patch(rect)

        ax.set_title(f"Zero Baseline Detection - {len(baselines)} leads", fontsize=16)
        ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()

        file_size_mb = os.path.getsize(save_path) / (1024**2)

    return file_size_mb
