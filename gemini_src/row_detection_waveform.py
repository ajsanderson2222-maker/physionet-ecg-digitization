"""
Waveform-activity-based ECG row detection
Detects the 4 horizontal rows by finding actual ECG signal activity
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
from scipy import signal, ndimage


def detect_signal_activity_projection(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Create a vertical projection showing where ECG signal activity is present

    Args:
        image: ECG image
        debug: Print debug info

    Returns:
        1D array of signal activity per row (higher = more signal)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    height, width = gray.shape

    # For each row, measure signal activity (vertical variation across columns)
    activity = np.zeros(height)

    for y in range(height):
        row = gray[y, :]
        # ECG signal has high variation (peaks and valleys)
        # Measure standard deviation and range
        activity[y] = np.std(row) + (np.max(row) - np.min(row)) * 0.1

    # Smooth to reduce noise
    window_size = min(51, height // 20 * 2 + 1)
    if window_size >= 3:
        activity_smooth = signal.savgol_filter(activity, window_length=window_size, polyorder=2)
    else:
        activity_smooth = activity

    if debug:
        print(f"Signal activity projection computed, range: [{activity_smooth.min():.1f}, {activity_smooth.max():.1f}]")

    return activity_smooth


def find_waveform_regions(activity: np.ndarray, image: np.ndarray, num_regions: int = 4,
                          debug: bool = False) -> List[Tuple[int, int]]:
    """
    Find the Y-bounds of waveform regions from activity projection

    Args:
        activity: 1D array of signal activity per row
        image: ECG image for pixel scanning
        num_regions: Expected number of waveform regions (default 4)
        debug: Print debug info

    Returns:
        List of (y_start, y_end) tuples for each waveform region
    """
    height = len(activity)

    # Find regions with high activity (above threshold)
    threshold = np.mean(activity) + np.std(activity) * 0.5
    high_activity = activity > threshold

    if debug:
        print(f"\nWaveform region detection:")
        print(f"  Activity threshold: {threshold:.1f}")
        print(f"  High activity rows: {np.sum(high_activity)}/{height}")

    # Label connected components (continuous regions of high activity)
    labeled, num_features = ndimage.label(high_activity)

    if debug:
        print(f"  Found {num_features} connected regions")

    if num_features == 0:
        return []

    # Get bounds of each region
    region_bounds = []
    for region_id in range(1, num_features + 1):
        region_mask = labeled == region_id
        region_indices = np.where(region_mask)[0]

        if len(region_indices) < 20:  # Skip very small regions (noise)
            continue

        y_start = int(region_indices[0])
        y_end = int(region_indices[-1])
        region_height = y_end - y_start

        # Calculate average activity in this region
        avg_activity = np.mean(activity[region_mask])

        region_bounds.append({
            'y_start': y_start,
            'y_end': y_end,
            'height': region_height,
            'avg_activity': avg_activity
        })

    # Sort by Y position (top to bottom)
    region_bounds.sort(key=lambda r: r['y_start'])

    if debug:
        print(f"  Valid regions after filtering:")
        for i, r in enumerate(region_bounds):
            print(f"    Region {i}: y=[{r['y_start']}, {r['y_end']}], "
                  f"height={r['height']}, activity={r['avg_activity']:.1f}")

    # We expect exactly 4 regions (3 main rows + rhythm strip)
    # If we have more, keep the first 4 from top to bottom (not by activity!)
    # The rhythm strip is always the 4th row, even if it has lower activity
    if len(region_bounds) > num_regions:
        if debug:
            print(f"  Too many regions ({len(region_bounds)}), keeping first {num_regions} from top")

        # Already sorted by Y position, just take first num_regions
        region_bounds = region_bounds[:num_regions]

    # If we have fewer than 4, try lowering threshold
    elif len(region_bounds) < num_regions:
        if debug:
            print(f"  Too few regions ({len(region_bounds)}), trying lower threshold")

        # Retry with lower threshold
        threshold_low = np.mean(activity) + np.std(activity) * 0.2
        high_activity_low = activity > threshold_low
        labeled_low, num_features_low = ndimage.label(high_activity_low)

        region_bounds_low = []
        for region_id in range(1, num_features_low + 1):
            region_mask = labeled_low == region_id
            region_indices = np.where(region_mask)[0]

            if len(region_indices) < 20:
                continue

            y_start = int(region_indices[0])
            y_end = int(region_indices[-1])
            avg_activity = np.mean(activity[region_mask])

            region_bounds_low.append({
                'y_start': y_start,
                'y_end': y_end,
                'height': y_end - y_start,
                'avg_activity': avg_activity
            })

        region_bounds_low.sort(key=lambda r: r['y_start'])

        if len(region_bounds_low) >= num_regions:
            if debug:
                print(f"  Found {len(region_bounds_low)} regions with lower threshold")
            region_bounds = region_bounds_low[:num_regions]

    # Expand bounds to capture full waveforms including peaks/valleys
    # that extend beyond the core activity region
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    width = gray.shape[1]

    for idx, r in enumerate(region_bounds):
        y_start_orig = r['y_start']
        y_end_orig = r['y_end']

        # Find actual min/max Y of waveform by scanning ALL columns
        # This captures even narrow peaks/valleys
        search_margin = 150  # Search 150 pixels beyond original bounds (increased to catch tall peaks)

        # Don't search into neighboring rows
        # Limit search to halfway to the next/previous row
        if idx > 0:
            # Don't search above midpoint to previous row
            prev_row_end = region_bounds[idx - 1]['y_end']
            midpoint_above = (prev_row_end + y_start_orig) // 2
            search_top = max(0, max(midpoint_above, y_start_orig - search_margin))
        else:
            # For the first row (Row 0), search more aggressively upward
            search_top = max(0, y_start_orig - search_margin)

        if idx < len(region_bounds) - 1:
            # Don't search below midpoint to next row
            next_row_start = region_bounds[idx + 1]['y_start']
            midpoint_below = (y_end_orig + next_row_start) // 2
            search_bottom = min(height - 1, min(midpoint_below, y_end_orig + search_margin))
        else:
            search_bottom = min(height - 1, y_end_orig + search_margin)

        # Extract region to search
        search_region = gray[search_top:search_bottom + 1, :]

        # Find dark pixels (ECG signal) in this search region
        # More permissive threshold to catch lighter lines and anti-aliased peaks
        dark_mask = search_region < 230  # Increased to 230 to catch more signal pixels

        # For each column, find min and max Y of dark pixels
        min_y = search_bottom
        max_y = search_top

        for col in range(width):
            col_dark = np.where(dark_mask[:, col])[0]

            if len(col_dark) > 0:
                # This column has signal
                col_min_y = search_top + col_dark[0]
                col_max_y = search_top + col_dark[-1]

                min_y = min(min_y, col_min_y)
                max_y = max(max_y, col_max_y)

        # Update bounds to capture full waveform
        # Add safety margin (larger for Row 0 to catch tall peaks)
        # Increased margins to prevent clipping of narrow peaks
        safety_margin_top = 30 if idx == 0 else 25
        safety_margin_bottom = 25
        r['y_start'] = max(0, min_y - safety_margin_top)
        r['y_end'] = min(height - 1, max_y + safety_margin_bottom)

    # Fix overlaps between rows
    for idx in range(len(region_bounds) - 1):
        current_row = region_bounds[idx]
        next_row = region_bounds[idx + 1]

        # If rows overlap, split the overlap region at the midpoint
        if current_row['y_end'] >= next_row['y_start']:
            midpoint = (current_row['y_end'] + next_row['y_start']) // 2
            current_row['y_end'] = midpoint - 1
            next_row['y_start'] = midpoint

    # Return as simple tuples
    return [(r['y_start'], r['y_end']) for r in region_bounds]


def detect_ecg_rows_by_waveform(image: np.ndarray, grid_result: dict,
                                debug: bool = False) -> List[Dict]:
    """
    Detect the 4 ECG rows by finding actual waveform activity

    Args:
        image: Corrected ECG image
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        List of row dictionaries with bounds
    """
    height, width = image.shape[:2]

    # Compute signal activity projection
    activity = detect_signal_activity_projection(image, debug=debug)

    # Exclude top 10% (header region) from consideration
    # Set activity to zero in header region to prevent detection there
    header_cutoff = int(height * 0.10)
    activity[:header_cutoff] = 0

    if debug:
        print(f"  Excluding top {header_cutoff} pixels (header region)")

    # Find the 4 waveform regions
    waveform_bounds = find_waveform_regions(activity, image, num_regions=4, debug=debug)

    if len(waveform_bounds) < 4:
        if debug:
            print(f"Failed to find 4 waveform regions (found {len(waveform_bounds)})")
        return []

    # Create row dictionaries
    row_names = [
        ['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6'],
        ['II']  # Rhythm strip
    ]

    rows = []

    for i, (y_start, y_end) in enumerate(waveform_bounds):
        is_rhythm = (i == 3)  # Fourth row is rhythm strip

        rows.append({
            'row_index': i,
            'y_start': int(y_start),
            'y_end': int(y_end),
            'x_start': 0,
            'x_end': width,
            'lead_names': row_names[i],
            'is_rhythm_strip': is_rhythm,
            'num_leads': 1 if is_rhythm else 4
        })

        if debug:
            print(f"  Row {i}: y=[{y_start}, {y_end}], height={y_end-y_start}px, "
                  f"leads={row_names[i]}{' (rhythm)' if is_rhythm else ''}")

    return rows
