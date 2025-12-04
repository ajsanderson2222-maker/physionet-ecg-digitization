"""
Grid line masking to isolate ECG waveforms
Removes grid lines while preserving ECG signal
"""

import numpy as np
import cv2
from typing import Tuple


def remove_grid_lines(image: np.ndarray, grid_result: dict,
                      debug: bool = False) -> np.ndarray:
    """
    Remove grid lines from image to isolate ECG waveforms

    Args:
        image: ECG image
        grid_result: Grid detection results with h_lines and v_lines
        debug: Print debug info

    Returns:
        Image with grid lines masked out (set to white)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        is_color = True
    else:
        gray = image.copy()
        is_color = False

    h_lines = grid_result.get('h_lines', [])
    v_lines = grid_result.get('v_lines', [])

    # Create mask (white = keep, black = remove)
    mask = np.ones_like(gray) * 255

    # Mask horizontal grid lines (±2 pixels around each line)
    line_thickness = 2
    for h_line in h_lines:
        y = int(h_line)
        y_min = max(0, y - line_thickness)
        y_max = min(gray.shape[0] - 1, y + line_thickness)
        mask[y_min:y_max + 1, :] = 0

    # Mask vertical grid lines (±2 pixels around each line)
    for v_line in v_lines:
        x = int(v_line)
        x_min = max(0, x - line_thickness)
        x_max = min(gray.shape[1] - 1, x + line_thickness)
        mask[:, x_min:x_max + 1] = 0

    # Apply mask to original image
    if is_color:
        # For color images, set masked areas to white
        result = image.copy()
        result[mask == 0] = [255, 255, 255]
    else:
        result = gray.copy()
        result[mask == 0] = 255

    if debug:
        masked_pixels = np.sum(mask == 0)
        total_pixels = mask.size
        print(f"Grid masking: removed {masked_pixels}/{total_pixels} pixels "
              f"({masked_pixels/total_pixels*100:.1f}%)")

    return result


def find_signal_extent(image_masked: np.ndarray, y_center: int,
                       max_search: int = 100, debug: bool = False) -> Tuple[int, int]:
    """
    Find the vertical extent of ECG signal around a center Y position
    Scans up and down from center until signal disappears

    Args:
        image_masked: Image with grid lines removed
        y_center: Center Y position to search around
        max_search: Maximum pixels to search up/down
        debug: Print debug info

    Returns:
        (y_min, y_max) tuple defining signal extent
    """
    if len(image_masked.shape) == 3:
        gray = cv2.cvtColor(image_masked, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_masked

    height, width = gray.shape

    # Find top extent (scan upward)
    y_min = y_center
    for dy in range(1, max_search + 1):
        y = y_center - dy
        if y < 0:
            y_min = 0
            break

        # Check if this row has signal (dark pixels)
        row = gray[y, :]
        dark_pixels = np.sum(row < 200)
        signal_ratio = dark_pixels / width

        if signal_ratio < 0.05:  # Less than 5% dark pixels = no signal
            y_min = y + 1
            break
    else:
        # Searched full range
        y_min = max(0, y_center - max_search)

    # Find bottom extent (scan downward)
    y_max = y_center
    for dy in range(1, max_search + 1):
        y = y_center + dy
        if y >= height:
            y_max = height - 1
            break

        # Check if this row has signal
        row = gray[y, :]
        dark_pixels = np.sum(row < 200)
        signal_ratio = dark_pixels / width

        if signal_ratio < 0.05:
            y_max = y - 1
            break
    else:
        # Searched full range
        y_max = min(height - 1, y_center + max_search)

    if debug:
        print(f"    Signal extent around y={y_center}: [{y_min}, {y_max}] (height={y_max-y_min})")

    return y_min, y_max


def refine_row_bounds_with_masking(image: np.ndarray, rows: list,
                                   grid_result: dict, debug: bool = False) -> list:
    """
    Refine row boundaries using grid masking to capture full waveforms

    Args:
        image: Original ECG image
        rows: List of row dictionaries with initial bounds
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        Updated list of rows with refined bounds
    """
    if debug:
        print("\nRefining row bounds with grid masking:")

    # Remove grid lines
    image_masked = remove_grid_lines(image, grid_result, debug=debug)

    # Refine each row's bounds
    for row in rows:
        y_start_orig = row['y_start']
        y_end_orig = row['y_end']
        y_center = (y_start_orig + y_end_orig) // 2

        # Find actual signal extent
        y_min, y_max = find_signal_extent(image_masked, y_center,
                                          max_search=150, debug=debug)

        # Update bounds with small safety margin
        row['y_start'] = max(0, y_min - 5)
        row['y_end'] = min(image.shape[0] - 1, y_max + 5)

        if debug:
            height_orig = y_end_orig - y_start_orig
            height_new = row['y_end'] - row['y_start']
            print(f"  Row {row['row_index']}: y=[{y_start_orig},{y_end_orig}] → "
                  f"[{row['y_start']},{row['y_end']}] (height {height_orig}→{height_new})")

    return rows
