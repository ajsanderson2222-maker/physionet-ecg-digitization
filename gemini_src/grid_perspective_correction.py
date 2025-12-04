"""
Grid-based perspective correction for ECG images
Uses detected grid intersections (not image corners) to deskew images
"""

import numpy as np
import cv2
from typing import Tuple, Optional, List


def find_grid_intersections(h_lines: np.ndarray, v_lines: np.ndarray,
                            margin: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Find 4 grid corner intersections for perspective correction

    Uses intersections slightly inward from edges (margin cells) for robustness

    Args:
        h_lines: Horizontal grid line positions
        v_lines: Vertical grid line positions
        margin: Number of grid cells to move inward from edges (default 1 for safety)

    Returns:
        (top_left, top_right, bottom_left, bottom_right) intersection points
    """
    h_lines = np.array(sorted(h_lines))
    v_lines = np.array(sorted(v_lines))

    # Ensure we have enough lines
    margin = min(margin, len(h_lines) // 2 - 1, len(v_lines) // 2 - 1)
    margin = max(0, margin)

    # Select grid lines slightly inward from edges
    h_top = h_lines[margin]
    h_bottom = h_lines[-(margin + 1)]
    v_left = v_lines[margin]
    v_right = v_lines[-(margin + 1)]

    # Calculate intersections
    top_left = np.array([v_left, h_top], dtype=np.float32)
    top_right = np.array([v_right, h_top], dtype=np.float32)
    bottom_left = np.array([v_left, h_bottom], dtype=np.float32)
    bottom_right = np.array([v_right, h_bottom], dtype=np.float32)

    return top_left, top_right, bottom_left, bottom_right


def calculate_ideal_rectangle(h_lines: np.ndarray, v_lines: np.ndarray,
                              margin: int = 1) -> Tuple[int, int]:
    """
    Calculate ideal rectangle dimensions based on detected grid spacing

    Args:
        h_lines: Horizontal grid line positions
        v_lines: Vertical grid line positions
        margin: Number of grid cells used as margin (default 1)

    Returns:
        (width, height) of ideal rectangle
    """
    h_lines = np.array(sorted(h_lines))
    v_lines = np.array(sorted(v_lines))

    # Calculate median spacing
    h_spacing = np.median(np.diff(h_lines))
    v_spacing = np.median(np.diff(v_lines))

    # Count number of boxes between corner points
    margin = min(margin, len(h_lines) // 2 - 1, len(v_lines) // 2 - 1)
    margin = max(0, margin)

    num_h_boxes = len(h_lines) - 2 * margin - 1
    num_v_boxes = len(v_lines) - 2 * margin - 1

    # Calculate ideal dimensions
    ideal_height = int(num_h_boxes * h_spacing)
    ideal_width = int(num_v_boxes * v_spacing)

    return ideal_width, ideal_height


def apply_grid_perspective_correction(image: np.ndarray,
                                      grid_result: dict,
                                      margin: int = 1,
                                      debug: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply perspective correction using grid intersections

    Args:
        image: Input image
        grid_result: Grid detection results with h_lines and v_lines
        margin: Number of grid cells to move inward from edges (default 1)
        debug: Print debug info

    Returns:
        (corrected_image, homography_matrix)
    """
    h_lines = grid_result.get('h_lines', [])
    v_lines = grid_result.get('v_lines', [])

    if len(h_lines) < 6 or len(v_lines) < 6:
        if debug:
            print(f"Not enough grid lines for perspective correction: "
                  f"H={len(h_lines)}, V={len(v_lines)}")
        return image, None

    h_lines = np.array(sorted(h_lines))
    v_lines = np.array(sorted(v_lines))

    # Calculate ideal dimensions
    margin = min(margin, len(h_lines) // 2 - 1, len(v_lines) // 2 - 1)
    margin = max(0, margin)

    h_lines_used = h_lines[margin:-(margin+1) if margin > 0 else None]
    v_lines_used = v_lines[margin:-(margin+1) if margin > 0 else None]

    h_spacing = np.median(np.diff(h_lines))
    v_spacing = np.median(np.diff(v_lines))

    ideal_height = int(len(h_lines_used) * h_spacing)
    ideal_width = int(len(v_lines_used) * v_spacing)

    # Use multiple grid intersections as control points, not just 4 corners
    # Sample every Nth line to get ~50-100 control points
    step = max(1, min(len(h_lines_used) // 10, len(v_lines_used) // 10))
    step = max(1, step)

    src_points_list = []
    dst_points_list = []

    for i, h_idx in enumerate(range(0, len(h_lines_used), step)):
        for j, v_idx in enumerate(range(0, len(v_lines_used), step)):
            # Source point: actual detected intersection
            src_x = v_lines_used[v_idx]
            src_y = h_lines_used[h_idx]
            src_points_list.append([src_x, src_y])

            # Destination point: ideal grid position
            dst_x = v_idx * v_spacing
            dst_y = h_idx * h_spacing
            dst_points_list.append([dst_x, dst_y])

    src_points = np.array(src_points_list, dtype=np.float32)
    dst_points = np.array(dst_points_list, dtype=np.float32)

    if debug:
        print(f"Using {len(src_points)} control points for transformation")
        print(f"Ideal rectangle: {ideal_width} × {ideal_height}")

    # Use findHomography with RANSAC for robust fitting with many points
    H, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, ransacReprojThreshold=5.0)

    if H is None:
        if debug:
            print("Failed to find homography")
        return image, None

    # Apply transformation
    corrected = cv2.warpPerspective(image, H, (ideal_width, ideal_height),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=(255, 255, 255))

    if debug:
        inliers = np.sum(mask) if mask is not None else len(src_points)
        print(f"Homography inliers: {inliers}/{len(src_points)}")
        print(f"Transformation applied: {image.shape} → {corrected.shape}")

    return corrected, H


def apply_grid_correction_to_pipeline(image_preprocessed: np.ndarray,
                                      image_original: np.ndarray,
                                      grid_result: dict,
                                      margin: int = 1,
                                      debug: bool = False) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Apply grid-based perspective correction to both preprocessed and original images
    Then re-run grid detection on corrected image for updated calibration

    Args:
        image_preprocessed: Preprocessed image used for grid detection
        image_original: Original image for signal extraction
        grid_result: Initial grid detection results
        margin: Number of grid cells to move inward from edges
        debug: Print debug info

    Returns:
        (corrected_preprocessed, corrected_original, updated_grid_result)
    """
    from grid_detector_fixed import detect_grid_consistent

    if debug:
        print("\n" + "="*80)
        print("GRID-BASED PERSPECTIVE CORRECTION")
        print("="*80)

    # Apply correction to preprocessed image
    corrected_preprocessed, H = apply_grid_perspective_correction(
        image_preprocessed, grid_result, margin=margin, debug=debug
    )

    if H is None:
        if debug:
            print("Skipping correction - insufficient grid lines")
        return image_preprocessed, image_original, grid_result

    # Apply same transformation to original image
    ideal_width, ideal_height = corrected_preprocessed.shape[1], corrected_preprocessed.shape[0]
    corrected_original = cv2.warpPerspective(
        image_original, H, (ideal_width, ideal_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    if debug:
        print(f"\nApplied same transformation to original image")

    # Re-run grid detection on corrected preprocessed image
    if debug:
        print(f"\nRe-running grid detection for updated calibration...")

    updated_grid_result = detect_grid_consistent(
        corrected_preprocessed, debug=debug
    )

    if debug:
        print(f"\nUpdated calibration: {updated_grid_result['mv_to_pixel']:.1f} px/mV")
        print("="*80)

    return corrected_preprocessed, corrected_original, updated_grid_result
