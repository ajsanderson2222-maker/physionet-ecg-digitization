"""
Row-based ECG trace detection
Detects the 4 horizontal rows of ECG traces (3 rows of 4 leads + 1 rhythm strip)
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
from scipy import signal


def detect_ecg_rows(image: np.ndarray, grid_result: dict,
                    debug: bool = False) -> List[Dict]:
    """
    Detect the 4 major horizontal rows of ECG traces

    Standard ECG layout:
    - Row 0: I, aVR, V1, V4 (top)
    - Row 1: II, aVL, V2, V5
    - Row 2: III, aVF, V3, V6
    - Row 3: II rhythm strip (bottom, full width)

    Args:
        image: Corrected ECG image with orthogonal grid
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        List of row dictionaries with bounds and baseline info
    """
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    height, width = image.shape[:2]

    if len(h_lines) < 10:
        if debug:
            print(f"Not enough horizontal lines: {len(h_lines)}")
        return []

    # Detect where actual ECG signal activity starts (skip header dynamically)
    # Check for signal activity after each horizontal line
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    first_signal_line = None
    for i, h_line in enumerate(h_lines):
        if h_line < height * 0.10:  # Skip very top (definitely header)
            continue
        if h_line > height * 0.40:  # Found nothing by 40%, use this
            break

        # Check if there's signal activity below this line
        test_height = min(100, height - int(h_line))
        test_region = gray[int(h_line):int(h_line + test_height), :]

        # Signal has high vertical variation
        if test_region.size > 0:
            col_std = np.std(test_region, axis=0)
            has_signal = np.mean(col_std) > 5.0  # Threshold for signal variance

            if has_signal:
                first_signal_line = h_line
                break

    if first_signal_line is None:
        # Fallback to percentage
        header_boundary = height * 0.15
    else:
        # Start slightly before first signal
        header_boundary = max(first_signal_line - 30, height * 0.05)

    h_lines_body = h_lines[h_lines > header_boundary]

    if len(h_lines_body) < 8:
        if debug:
            print(f"Not enough body lines after header: {len(h_lines_body)}")
        return []

    # Detect rhythm strip by looking for a large gap between rows
    # The rhythm strip typically has a bigger gap above it
    gaps = np.diff(h_lines_body)
    median_gap = np.median(gaps)

    # Find the largest gap in the bottom half of the image
    bottom_half_idx = len(h_lines_body) // 2
    bottom_gaps = gaps[bottom_half_idx:]
    bottom_gap_indices = np.arange(bottom_half_idx, len(gaps))

    # Rhythm strip boundary is after the largest gap in bottom half
    if len(bottom_gaps) > 0:
        largest_gap_idx = bottom_gap_indices[np.argmax(bottom_gaps)]
        rhythm_boundary_line = h_lines_body[largest_gap_idx + 1]

        if debug:
            print(f"  Largest gap in bottom half: {np.max(bottom_gaps):.1f} at y={rhythm_boundary_line:.1f}")

        h_lines_main = h_lines_body[h_lines_body < rhythm_boundary_line]
        h_lines_rhythm = h_lines_body[h_lines_body >= rhythm_boundary_line]
    else:
        # Fallback to percentage
        rhythm_boundary = height * 0.65
        h_lines_main = h_lines_body[h_lines_body < rhythm_boundary]
        h_lines_rhythm = h_lines_body[h_lines_body >= rhythm_boundary]

    if debug:
        print(f"\nRow detection:")
        print(f"  Total H-lines: {len(h_lines)}")
        print(f"  Header boundary: y={header_boundary:.1f} (signal starts at {first_signal_line})")
        print(f"  Body H-lines: {len(h_lines_body)}")
        print(f"  Main region lines: {len(h_lines_main)}")
        print(f"  Rhythm region lines: {len(h_lines_rhythm)}")

    # Identify row divisions in main region
    # Standard ECG: 3 rows of roughly equal height
    if len(h_lines_main) < 6:
        if debug:
            print("Not enough lines to divide into 3 rows")
        return []

    # Calculate gaps between consecutive lines to find row boundaries
    # Larger gaps indicate row separations
    gaps = np.diff(h_lines_main)
    median_gap = np.median(gaps)

    # Row boundaries are where gap is significantly larger than median
    # (typically 2-3x the normal grid spacing)
    large_gaps = gaps > median_gap * 1.5
    gap_indices = np.where(large_gaps)[0]

    if debug:
        print(f"  Median gap: {median_gap:.1f}")
        print(f"  Large gaps at indices: {gap_indices}")

    # Divide main region into 3 equal parts if no clear gaps found
    if len(gap_indices) < 2:
        # Fallback: divide into 3 equal rows
        main_height = h_lines_main[-1] - h_lines_main[0]
        row_height = main_height / 3

        row_boundaries = [
            h_lines_main[0],
            h_lines_main[0] + row_height,
            h_lines_main[0] + 2 * row_height,
            h_lines_main[-1]
        ]

        if debug:
            print(f"  Using equal division (no clear gaps)")
    else:
        # Use detected gaps as row boundaries
        # Take first 2 significant gaps to divide into 3 rows
        gap_positions = gap_indices[:2] if len(gap_indices) >= 2 else gap_indices

        row_boundaries = [h_lines_main[0]]
        for gap_idx in gap_positions:
            row_boundaries.append(h_lines_main[gap_idx + 1])
        row_boundaries.append(h_lines_main[-1])

        if debug:
            print(f"  Using detected gaps")

    # Create row regions
    rows = []

    # Rows 0-2: Main ECG rows (will be split into 4 leads each)
    row_names = [
        ['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6']
    ]

    for i in range(min(3, len(row_boundaries) - 1)):
        y_start = int(row_boundaries[i])
        y_end = int(row_boundaries[i + 1])

        rows.append({
            'row_index': i,
            'y_start': y_start,
            'y_end': y_end,
            'x_start': 0,
            'x_end': width,
            'lead_names': row_names[i],
            'is_rhythm_strip': False,
            'num_leads': 4
        })

        if debug:
            print(f"  Row {i}: y=[{y_start}, {y_end}], height={y_end-y_start}px, leads={row_names[i]}")

    # Row 3: Rhythm strip (full width, single lead)
    # Find where rhythm strip actually ends (exclude footer)
    if len(h_lines_rhythm) > 2:
        y_start = int(h_lines_rhythm[0])

        # Detect where signal activity ends (to exclude footer)
        # Check vertical variation in bottom region
        search_start = y_start
        search_end = height

        # Scan from bottom up to find last row with signal
        last_signal_y = height
        step_size = 50

        for y in range(search_end - step_size, search_start, -step_size):
            test_region = gray[y:y+step_size, :]
            if test_region.size > 0:
                col_std = np.std(test_region, axis=0)
                has_signal = np.mean(col_std) > 5.0

                if has_signal:
                    last_signal_y = y + step_size
                    break

        # Add some margin below the last signal
        y_end = min(last_signal_y + 100, height)

        # Only add rhythm strip if it's large enough to contain a signal
        rhythm_height = y_end - y_start
        if rhythm_height > 150:  # Minimum reasonable height for rhythm strip
            rows.append({
                'row_index': 3,
                'y_start': y_start,
                'y_end': y_end,
                'x_start': 0,
                'x_end': width,
                'lead_names': ['II'],
                'is_rhythm_strip': True,
                'num_leads': 1
            })

            if debug:
                print(f"  Row 3 (rhythm): y=[{y_start}, {y_end}], height={y_end-y_start}px, leads=['II']")
        else:
            if debug:
                print(f"  Row 3 (rhythm): SKIPPED - too small ({rhythm_height}px)")

    if debug:
        print(f"\nDetected {len(rows)} rows")

    return rows


def detect_baseline_in_row(row_image: np.ndarray, debug: bool = False) -> float:
    """
    Detect the baseline (0mV reference line) within a row

    The baseline is typically the most prominent horizontal line
    (the one with the most horizontal pixels)

    Args:
        row_image: Image region of a single row
        debug: Print debug info

    Returns:
        Y-coordinate of baseline (relative to row image)
    """
    if len(row_image.shape) == 3:
        gray = cv2.cvtColor(row_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = row_image.copy()

    height = gray.shape[0]

    # Project horizontally: count dark pixels in each row
    # The baseline has many dark pixels from the horizontal grid line
    h_projection = np.sum(gray < 200, axis=1)

    # Smooth the projection to reduce noise
    window_size = min(21, height // 10 * 2 + 1)
    if window_size >= 3:
        h_projection_smooth = signal.savgol_filter(
            h_projection,
            window_length=window_size,
            polyorder=2
        )
    else:
        h_projection_smooth = h_projection

    # Find peaks (rows with many horizontal pixels)
    peaks, properties = signal.find_peaks(
        h_projection_smooth,
        prominence=np.std(h_projection_smooth) * 0.3,
        distance=height // 20
    )

    if len(peaks) == 0:
        # Fallback: use middle of row
        baseline_y = height // 2
        if debug:
            print(f"    No peaks found, using middle: {baseline_y}")
    else:
        # Choose the most prominent peak in the middle 60% of the row
        middle_peaks = peaks[(peaks > height * 0.2) & (peaks < height * 0.8)]

        if len(middle_peaks) > 0:
            prominences = properties['prominences']
            # Get prominences of middle peaks
            middle_peak_indices = [np.where(peaks == p)[0][0] for p in middle_peaks]
            middle_prominences = prominences[middle_peak_indices]
            baseline_y = float(middle_peaks[np.argmax(middle_prominences)])
        else:
            # No peaks in middle, use most prominent overall
            baseline_y = float(peaks[np.argmax(properties['prominences'])])

        if debug:
            print(f"    Found {len(peaks)} peaks, baseline at: {baseline_y:.1f}")

    return baseline_y
