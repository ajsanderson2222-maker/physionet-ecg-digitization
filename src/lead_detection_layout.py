"""
Layout-based lead detection for ECG images
Uses physical position and standard ECG layouts to identify leads
More reliable than OCR for small/damaged text
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
from scipy import ndimage


# Standard ECG layout mappings
LAYOUT_MAPPINGS = {
    # 3 rows × 4 columns layout (most common)
    '3x4': [
        ['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6']
    ],
    # 4 rows × 3 columns layout (alternative)
    '4x3': [
        ['I', 'II', 'III'],
        ['aVR', 'aVL', 'aVF'],
        ['V1', 'V2', 'V3'],
        ['V4', 'V5', 'V6']
    ],
    # 4 rows × 4 columns layout (with some empty cells)
    '4x4': [
        ['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6'],
        [None, None, None, None]  # Empty row
    ],
    # 6 rows × 2 columns layout (less common)
    '6x2': [
        ['I', 'aVR'],
        ['II', 'aVL'],
        ['III', 'aVF'],
        ['V1', 'V2'],
        ['V3', 'V4'],
        ['V5', 'V6']
    ]
}


def detect_signal_activity(region_image: np.ndarray, threshold: float = 0.03) -> bool:
    """
    Detect if a region contains significant ECG signal activity

    Args:
        region_image: Image region to analyze
        threshold: Threshold for signal variance (as fraction of 255, default 0.03 = ~8 gray levels)

    Returns:
        True if region contains ECG signal
    """
    if region_image.size == 0:
        return False

    # Convert to grayscale
    if len(region_image.shape) == 3:
        gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = region_image.copy()

    # Calculate vertical variation (ECG signals have high vertical variation)
    # Use standard deviation across rows
    row_std = np.std(gray, axis=1)

    # Check if there's significant variation indicating ECG waveform
    # Lower threshold to catch even faint signals
    has_signal = np.mean(row_std) > threshold * 255

    return has_signal


def detect_ecg_layout(image: np.ndarray, grid_result: dict,
                     debug: bool = False) -> Tuple[str, List[Tuple]]:
    """
    Detect the ECG layout by analyzing signal activity in grid cells

    Args:
        image: ECG image
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        (layout_type, list of (row, col) positions with signals)
    """
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    v_lines = np.array(sorted(grid_result.get('v_lines', [])))

    if len(h_lines) < 2 or len(v_lines) < 2:
        return None, []

    height, width = image.shape[:2]

    # Find first h_line with actual ECG signal activity instead of fixed boundary
    # This avoids cutting off leads in varying header sizes
    first_signal_line = None
    for i, h_line in enumerate(h_lines):
        if h_line < height * 0.10:  # Skip very top (definitely header)
            continue
        if h_line > height * 0.75:  # Don't search too far down
            break

        # Check if there's signal activity below this line
        test_region = image[int(h_line):int(min(h_line + 150, height)), :]
        if detect_signal_activity(test_region, threshold=0.02):
            first_signal_line = h_line
            break

    # Use detected first signal line or fallback to 15%
    if first_signal_line is not None:
        header_boundary = first_signal_line - 50  # Start slightly before first signal
    else:
        header_boundary = height * 0.15

    h_lines = h_lines[h_lines > header_boundary]

    # Identify rhythm strip region (bottom ~30% of image, full width)
    rhythm_boundary = height * 0.65
    h_lines_main = h_lines[h_lines < rhythm_boundary]

    # Define grid cells using line positions
    # Use standard ECG row/column structure instead of sampling grid lines

    # Standard ECG: 3-4 rows of equal height in main region
    # Each row typically spans 200-250 pixels
    if len(h_lines_main) > 0:
        main_height = h_lines_main[-1] - h_lines_main[0]
        num_rows = max(3, min(4, int(main_height / 200)))  # 3 or 4 rows

        # Create evenly spaced row divisions
        h_divisions = np.linspace(h_lines_main[0], h_lines_main[-1], num_rows + 1)
    else:
        # Fallback: divide vertically into 3 equal parts
        h_divisions = np.linspace(header_boundary, rhythm_boundary, 4)

    # Standard ECG: 3 or 4 columns of equal width
    if len(v_lines) > 0:
        main_width = v_lines[-1] - v_lines[0]
        num_cols = 4 if main_width / width > 0.7 else 3  # 4 cols if nearly full width

        # Create evenly spaced column divisions
        v_divisions = np.linspace(v_lines[0], v_lines[-1], num_cols + 1)
    else:
        # Fallback: divide horizontally into 3 or 4 equal parts
        v_divisions = np.linspace(0, width, 4)

    # Detect signal activity in each cell
    signal_grid = []

    for i in range(len(h_divisions) - 1):
        row_signals = []
        for j in range(len(v_divisions) - 1):
            y_start = int(h_divisions[i])
            y_end = int(h_divisions[i + 1])
            x_start = int(v_divisions[j])
            x_end = int(v_divisions[j + 1])

            region = image[y_start:y_end, x_start:x_end]
            has_signal = detect_signal_activity(region)
            row_signals.append(has_signal)

            if debug and has_signal:
                print(f"  Signal at row {i}, col {j}: ({x_start}, {y_start}) to ({x_end}, {y_end})")

        signal_grid.append(row_signals)

    # Count active rows and columns
    active_positions = []
    for i, row in enumerate(signal_grid):
        for j, has_signal in enumerate(row):
            if has_signal:
                active_positions.append((i, j))

    if len(active_positions) == 0:
        return None, []

    # Determine layout based on active cells
    num_rows = len(signal_grid)
    num_cols = len(signal_grid[0]) if len(signal_grid) > 0 else 0

    # Identify layout type
    layout_type = None
    if num_rows == 3 and num_cols == 4:
        layout_type = '3x4'
    elif num_rows == 4 and num_cols == 4:
        layout_type = '4x4'
    elif num_rows == 4 and num_cols == 3:
        layout_type = '4x3'
    elif num_rows == 6 and num_cols == 2:
        layout_type = '6x2'
    else:
        # Default to closest match
        if num_rows == 3:
            layout_type = '3x4'
        elif num_rows == 4:
            if num_cols >= 4:
                layout_type = '4x4'
            else:
                layout_type = '4x3'
        elif num_rows >= num_cols:
            layout_type = '4x3'
        else:
            layout_type = '3x4'

    if debug:
        print(f"\nDetected layout: {num_rows}×{num_cols} → {layout_type}")
        print(f"Active cells: {len(active_positions)}")

    return layout_type, active_positions, h_divisions, v_divisions


def detect_lead_regions_layout(image: np.ndarray, grid_result: dict,
                               debug: bool = False) -> List[Dict]:
    """
    Detect lead regions using layout analysis (no OCR required)

    Args:
        image: ECG image
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        List of lead regions with names and bounds
    """
    # Detect layout
    layout_type, active_positions, h_divisions, v_divisions = detect_ecg_layout(
        image, grid_result, debug=debug
    )

    if layout_type is None or len(active_positions) == 0:
        if debug:
            print("Failed to detect layout")
        return []

    # Get lead name mapping for this layout
    lead_mapping = LAYOUT_MAPPINGS.get(layout_type)
    if lead_mapping is None:
        if debug:
            print(f"No mapping for layout {layout_type}")
        return []

    # Create regions for detected leads
    regions = []
    height, width = image.shape[:2]

    for row, col in active_positions:
        # Get lead name from mapping
        if row < len(lead_mapping) and col < len(lead_mapping[row]):
            lead_name = lead_mapping[row][col]
        else:
            continue

        # Skip empty cells (None in mapping)
        if lead_name is None:
            continue

        # Get bounds from divisions
        if row >= len(h_divisions) - 1 or col >= len(v_divisions) - 1:
            continue

        y_start = int(h_divisions[row])
        y_end = int(h_divisions[row + 1])
        x_start = int(v_divisions[col])
        x_end = int(v_divisions[col + 1])

        region = {
            'lead_name': lead_name,
            'x_start': x_start,
            'x_end': x_end,
            'y_start': y_start,
            'y_end': y_end,
            'is_rhythm_strip': False
        }

        regions.append(region)

        if debug:
            print(f"{lead_name:12s}: region ({x_start}, {y_start}) to ({x_end}, {y_end})")

    # Check for rhythm strip (bottom region, full width)
    rhythm_boundary = height * 0.65
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    h_lines_bottom = h_lines[h_lines > rhythm_boundary]

    if len(h_lines_bottom) > 2:
        # Rhythm strip exists
        y_start = int(h_lines_bottom[0])
        y_end = height
        x_start = 0
        x_end = width

        region_rhythm = image[y_start:y_end, x_start:x_end]
        if detect_signal_activity(region_rhythm):
            regions.append({
                'lead_name': 'II (rhythm)',
                'x_start': x_start,
                'x_end': x_end,
                'y_start': y_start,
                'y_end': y_end,
                'is_rhythm_strip': True
            })

            if debug:
                print(f"{'II (rhythm)':12s}: region ({x_start}, {y_start}) to ({x_end}, {y_end})")

    if debug:
        print(f"\nTotal regions detected: {len(regions)}")

    return regions
