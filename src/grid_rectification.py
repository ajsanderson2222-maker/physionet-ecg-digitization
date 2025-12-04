"""
Grid rectification - dewarp images using detected grid lines
Corrects perspective distortion and warping to create perfectly aligned grids
"""

import numpy as np
import cv2
from typing import Tuple, List, Optional


def rectify_grid(image: np.ndarray, h_lines: List[float], v_lines: List[float],
                 target_spacing: float = 39.0, debug: bool = False) -> Tuple[np.ndarray, bool]:
    """
    Rectify image using detected grid lines

    Args:
        image: Input image
        h_lines: Y-coordinates of detected horizontal lines
        v_lines: X-coordinates of detected vertical lines
        target_spacing: Target spacing between lines in pixels (39 = 5mm large boxes)
        debug: Print debug info

    Returns:
        (rectified_image, success)
    """

    if len(h_lines) < 5 or len(v_lines) < 5:
        if debug:
            print(f"Not enough grid lines detected (H:{len(h_lines)}, V:{len(v_lines)})")
        return image, False

    # Convert to numpy arrays and sort
    h_lines = np.sort(np.array(h_lines))
    v_lines = np.sort(np.array(v_lines))

    # Limit to prevent excessive computation
    # IMPORTANT: Sample lines that span the ENTIRE image, not just the first N
    MAX_LINES = 50
    if len(h_lines) > MAX_LINES:
        # Take evenly spaced indices across full range
        h_indices = np.linspace(0, len(h_lines)-1, MAX_LINES, dtype=int)
        h_lines = h_lines[h_indices]
    if len(v_lines) > MAX_LINES:
        v_indices = np.linspace(0, len(v_lines)-1, MAX_LINES, dtype=int)
        v_lines = v_lines[v_indices]

    # Create source control points (actual detected grid intersections)
    src_points = []
    for y in h_lines:
        for x in v_lines:
            src_points.append([x, y])
    src_points = np.array(src_points, dtype=np.float32)

    # Calculate ideal spacing in the warped image
    # Use the median spacing to avoid outliers
    h_spacings = np.diff(h_lines)
    v_spacings = np.diff(v_lines)
    ideal_h_spacing = np.median(h_spacings)
    ideal_v_spacing = np.median(v_spacings)

    # Create destination control points (evenly-spaced grid preserving original extent)
    # Start from the first line position and space evenly
    dst_points = []
    for i, _ in enumerate(h_lines):
        for j, _ in enumerate(v_lines):
            # Space evenly but preserve the original span
            dst_points.append([v_lines[0] + j * ideal_v_spacing,
                              h_lines[0] + i * ideal_h_spacing])
    dst_points = np.array(dst_points, dtype=np.float32)

    # Keep original image dimensions (just straighten, don't resize)
    output_width = image.shape[1]
    output_height = image.shape[0]

    try:
        # Use thin plate spline (TPS) transformation for smooth warping
        # This handles non-linear warping better than homography
        tps = cv2.createThinPlateSplineShapeTransformer()

        # Reshape for TPS
        src_shape = src_points.reshape(1, -1, 2)
        dst_shape = dst_points.reshape(1, -1, 2)

        # Estimate transformation
        tps.estimateTransformation(dst_shape, src_shape, matches=None)

        # Apply transformation using remap
        # Create coordinate grid for output image
        x_coords = np.arange(output_width, dtype=np.float32)
        y_coords = np.arange(output_height, dtype=np.float32)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)

        # Flatten and reshape for TPS
        dst_grid = np.column_stack([x_grid.ravel(), y_grid.ravel()])
        dst_grid = dst_grid.reshape(1, -1, 2)

        # Transform coordinates
        src_grid = tps.applyTransformation(dst_grid)[1]
        src_grid = src_grid.reshape(output_height, output_width, 2)

        # Extract map coordinates
        map_x = src_grid[:, :, 0].astype(np.float32)
        map_y = src_grid[:, :, 1].astype(np.float32)

        # Remap image
        rectified = cv2.remap(image, map_x, map_y,
                              interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

        if debug:
            print(f"Grid rectified: {image.shape} → {rectified.shape}")
            print(f"  H lines: {len(h_lines)}, V lines: {len(v_lines)}")
            print(f"  Target spacing: {target_spacing} px")

        return rectified, True

    except Exception as e:
        if debug:
            print(f"Grid rectification failed: {e}")

        # Fallback: try simple homography if we have enough points
        if len(h_lines) >= 4 and len(v_lines) >= 4:
            try:
                # Use a grid of points (not just corners) for better alignment
                # Select evenly spaced grid points
                h_indices = np.linspace(0, len(h_lines)-1, min(5, len(h_lines)), dtype=int)
                v_indices = np.linspace(0, len(v_lines)-1, min(5, len(v_lines)), dtype=int)

                src_pts = []
                dst_pts = []

                # Calculate ideal spacing
                ideal_h_spacing = np.median(np.diff(h_lines))
                ideal_v_spacing = np.median(np.diff(v_lines))

                # Find the bounding box of detected grid lines
                min_x = np.min(v_lines)
                max_x = np.max(v_lines)
                min_y = np.min(h_lines)
                max_y = np.max(h_lines)
                
                # Calculate the center of the grid
                center_x = (min_x + max_x) / 2
                center_y = (min_y + max_y) / 2
                
                # Calculate how many lines we have
                num_h = len(h_indices)
                num_v = len(v_indices)
                
                # Create destination grid that is perfectly horizontal and vertical
                # All horizontal lines should be at fixed y positions (perfectly horizontal)
                # All vertical lines should be at fixed x positions (perfectly vertical)
                # Center the grid around the image center
                
                for i_idx, i in enumerate(h_indices):
                    for j_idx, j in enumerate(v_indices):
                        # Source: actual detected position (warped grid intersection)
                        src_pts.append([v_lines[j], h_lines[i]])
                        
                        # Destination: perfectly horizontal and vertical grid
                        # Calculate positions relative to center, then offset
                        # Horizontal lines: fixed y, varying x (but we want them horizontal)
                        # Vertical lines: fixed x, varying y (but we want them vertical)
                        # For a perfect grid: all points on same horizontal line have same y
                        #                  all points on same vertical line have same x
                        
                        # Calculate destination y (horizontal line position)
                        dst_y_offset = (i_idx - (num_h - 1) / 2) * ideal_h_spacing
                        dst_y = center_y + dst_y_offset
                        
                        # Calculate destination x (vertical line position)  
                        dst_x_offset = (j_idx - (num_v - 1) / 2) * ideal_v_spacing
                        dst_x = center_x + dst_x_offset
                        
                        dst_pts.append([dst_x, dst_y])

                src_pts = np.array(src_pts, dtype=np.float32)
                dst_pts = np.array(dst_pts, dtype=np.float32)

                # Use homography (handles more complex warping than perspective)
                M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

                if M is not None:
                    rectified = cv2.warpPerspective(image, M, (output_width, output_height))

                    if debug:
                        print(f"Used homography fallback with {len(src_pts)} control points")
                        print(f"  Source grid span: x=[{min_x:.1f}, {max_x:.1f}], y=[{min_y:.1f}, {max_y:.1f}]")
                        print(f"  Destination grid: perfectly horizontal/vertical")

                    return rectified, True
            except Exception as e:
                if debug:
                    print(f"Homography fallback failed: {e}")
                pass

        return image, False


def rectify_with_grid_detection(image: np.ndarray, grid_result: dict,
                                 debug: bool = False) -> Tuple[np.ndarray, bool]:
    """
    Convenience function that takes grid detection result and rectifies image

    Args:
        image: Input image
        grid_result: Output from detect_grid_robust_improved()
        debug: Print debug info

    Returns:
        (rectified_image, success)
    """
    h_lines = grid_result.get('h_lines', [])
    v_lines = grid_result.get('v_lines', [])

    # Calculate target spacing from detected spacing
    h_spacing = grid_result.get('h_spacing', 39.0)
    v_spacing = grid_result.get('v_spacing', 39.0)
    target_spacing = (h_spacing + v_spacing) / 2

    # Ensure target spacing is reasonable (for 5mm large boxes: ~35-45 px)
    if target_spacing < 30 or target_spacing > 50:
        target_spacing = 39.0  # Default to standard spacing

    return rectify_grid(image, h_lines, v_lines, target_spacing, debug)


def visualize_rectification(original: np.ndarray, rectified: np.ndarray,
                            grid_result: dict, save_path: str,
                            max_size_mb: float = 4.0):
    """
    Create before/after visualization of grid rectification

    Args:
        original: Original image
        rectified: Rectified image
        grid_result: Grid detection results
        save_path: Path to save visualization
        max_size_mb: Maximum file size in MB
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Original with grid overlay
    img_with_grid = original.copy()
    h_lines = grid_result.get('h_lines', [])
    v_lines = grid_result.get('v_lines', [])

    # Draw detected lines (limit to avoid clutter)
    for y in h_lines[:30]:
        cv2.line(img_with_grid, (0, int(y)), (img_with_grid.shape[1], int(y)),
                (0, 0, 255), 1)
    for x in v_lines[:30]:
        cv2.line(img_with_grid, (int(x), 0), (int(x), img_with_grid.shape[0]),
                (255, 0, 0), 1)

    axes[0].imshow(cv2.cvtColor(img_with_grid, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Before Rectification\n{original.shape[1]}×{original.shape[0]}\n"
                     f"H: {len(h_lines)} lines, V: {len(v_lines)} lines")
    axes[0].axis('off')

    # Rectified image
    axes[1].imshow(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"After Rectification\n{rectified.shape[1]}×{rectified.shape[0]}\n"
                     f"Grid spacing: {grid_result.get('h_spacing', 0):.1f} px")
    axes[1].axis('off')

    plt.tight_layout()

    # Save with appropriate DPI to stay under size limit
    dpi = 80
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()

    # Check file size
    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)

    # If too large, reduce DPI and re-save
    if file_size_mb > max_size_mb:
        dpi = int(dpi * (max_size_mb / file_size_mb) * 0.9)  # 90% of target
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        axes[0].imshow(cv2.cvtColor(img_with_grid, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Before Rectification\n{original.shape[1]}×{original.shape[0]}")
        axes[0].axis('off')

        axes[1].imshow(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"After Rectification\n{rectified.shape[1]}×{rectified.shape[0]}")
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()

        file_size_mb = os.path.getsize(save_path) / (1024**2)

    return file_size_mb
