#!/usr/bin/env python3
"""
Grid Rectification (Stage 1)

Detects ECG grid lines and warps image to make grid perfectly straight and evenly spaced.
Uses thin-plate spline (TPS) transformation for non-linear warping.
"""

import cv2
import numpy as np
from scipy import signal
from scipy.interpolate import RBFInterpolator
import matplotlib.pyplot as plt


def detect_grid_lines_robust(img, axis='horizontal', expected_spacing_mm=1.0, dpi=300):
    """
    Robust grid line detection using projection + peak finding.

    Args:
        img: Grayscale image
        axis: 'horizontal' or 'vertical'
        expected_spacing_mm: Expected grid spacing in mm (1.0 for small grid)
        dpi: Image DPI (used to estimate spacing in pixels)

    Returns:
        Array of line positions in pixels
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    # Expected spacing in pixels (rough estimate)
    expected_spacing_px = int(expected_spacing_mm * dpi / 25.4)  # 25.4 mm/inch

    if axis == 'horizontal':
        # Average across width to get horizontal projection
        projection = gray.mean(axis=1)
    else:
        # Average across height to get vertical projection
        projection = gray.mean(axis=0)

    # Smooth projection
    window_size = max(3, expected_spacing_px // 4)
    if window_size % 2 == 0:
        window_size += 1
    projection_smooth = signal.medfilt(projection, window_size)

    # Find peaks (dark lines = minima in projection)
    # Use negative projection so dark lines become peaks
    peaks, properties = signal.find_peaks(
        -projection_smooth,
        distance=expected_spacing_px // 2,  # Minimum spacing between peaks
        prominence=2  # Minimum prominence to avoid noise
    )

    return peaks


def detect_grid_intersections(img, max_points=500):
    """
    Detect grid intersection points using line detection.

    Args:
        img: RGB or grayscale image
        max_points: Maximum number of intersection points to return

    Returns:
        Nx2 array of (x, y) intersection points
    """
    # Detect horizontal and vertical lines
    h_lines = detect_grid_lines_robust(img, axis='horizontal')
    v_lines = detect_grid_lines_robust(img, axis='vertical')

    print(f"  Detected {len(h_lines)} horizontal lines, {len(v_lines)} vertical lines")

    # Generate all intersection points
    intersections = []
    for y in h_lines:
        for x in v_lines:
            intersections.append([x, y])

    intersections = np.array(intersections, dtype=np.float32)

    # Subsample if too many points
    if len(intersections) > max_points:
        # Uniform random sampling
        indices = np.random.choice(len(intersections), max_points, replace=False)
        intersections = intersections[indices]
        print(f"  Subsampled to {max_points} points")

    return intersections


def generate_perfect_grid(h_lines, v_lines):
    """
    Generate perfectly evenly-spaced grid positions.

    Args:
        h_lines: Detected horizontal line positions
        v_lines: Detected vertical line positions

    Returns:
        Nx2 array of (x, y) perfect grid positions
    """
    # Compute median spacing
    h_spacing = np.median(np.diff(h_lines)) if len(h_lines) > 1 else 10
    v_spacing = np.median(np.diff(v_lines)) if len(v_lines) > 1 else 10

    # Generate evenly spaced grid
    h_start = h_lines[0]
    v_start = v_lines[0]

    h_perfect = h_start + np.arange(len(h_lines)) * h_spacing
    v_perfect = v_start + np.arange(len(v_lines)) * v_spacing

    # Generate intersection points
    perfect_grid = []
    for y in h_perfect:
        for x in v_perfect:
            perfect_grid.append([x, y])

    return np.array(perfect_grid, dtype=np.float32)


def compute_rbf_warp(src_points, dst_points, img_shape, smoothing=1.0):
    """
    Compute RBF (Radial Basis Function) warp from source to destination points.
    This is a smooth, non-linear transformation similar to TPS.

    Args:
        src_points: Nx2 array of actual grid positions
        dst_points: Nx2 array of expected (perfect) grid positions
        img_shape: (height, width) of image
        smoothing: Smoothing parameter (higher = smoother, less exact)

    Returns:
        map_x, map_y: Mapping arrays for cv2.remap
    """
    h, w = img_shape[:2]

    # Create RBF interpolators for x and y separately
    rbf_x = RBFInterpolator(src_points, dst_points[:, 0], smoothing=smoothing, kernel='thin_plate_spline')
    rbf_y = RBFInterpolator(src_points, dst_points[:, 1], smoothing=smoothing, kernel='thin_plate_spline')

    # Create mesh grid of all pixel positions
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    pixel_coords = np.stack([x_coords.ravel(), y_coords.ravel()], axis=1).astype(np.float32)

    # Apply RBF transformation
    print("  Computing RBF warp (this may take a moment)...")
    warped_x = rbf_x(pixel_coords).reshape(h, w).astype(np.float32)
    warped_y = rbf_y(pixel_coords).reshape(h, w).astype(np.float32)

    return warped_x, warped_y


def rectify_image(img, src_points, dst_points, smoothing=1.0):
    """
    Apply grid rectification to image using RBF warp.

    Args:
        img: Input image (after Stage 0 homography correction)
        src_points: Actual grid intersection positions
        dst_points: Perfect grid intersection positions
        smoothing: Smoothing parameter

    Returns:
        Rectified image with perfect grid
    """
    # Compute warp
    map_x, map_y = compute_rbf_warp(src_points, dst_points, img.shape, smoothing)

    # Apply warp using cv2.remap
    rectified = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    return rectified


def visualize_grid_detection(img, src_points, dst_points, h_lines, v_lines, save_path):
    """Visualize detected grid and rectification."""

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))

    # 1. Original with detected grid lines
    ax = axes[0]
    ax.imshow(img, cmap='gray' if len(img.shape) == 2 else None)

    # Draw horizontal lines
    for y in h_lines[::5]:  # Show every 5th line
        ax.axhline(y, color='red', alpha=0.3, linewidth=0.5)

    # Draw vertical lines
    for x in v_lines[::5]:  # Show every 5th line
        ax.axvline(x, color='blue', alpha=0.3, linewidth=0.5)

    # Sample some intersection points
    sample_idx = np.random.choice(len(src_points), min(100, len(src_points)), replace=False)
    ax.scatter(src_points[sample_idx, 0], src_points[sample_idx, 1],
               c='lime', s=10, alpha=0.5, marker='o')

    ax.set_title(f'Detected Grid\n({len(h_lines)} H lines, {len(v_lines)} V lines, {len(src_points)} points)',
                fontsize=14, fontweight='bold')
    ax.axis('off')

    # 2. Perfect grid points
    ax = axes[1]
    ax.imshow(img, cmap='gray' if len(img.shape) == 2 else None)
    ax.scatter(dst_points[sample_idx, 0], dst_points[sample_idx, 1],
               c='cyan', s=10, alpha=0.5, marker='o')
    ax.set_title('Perfect Grid Target', fontsize=14, fontweight='bold')
    ax.axis('off')

    # 3. Displacement field
    ax = axes[2]
    displacement = dst_points - src_points

    # Subsample for visualization
    subsample = slice(None, None, max(1, len(src_points) // 50))
    ax.quiver(src_points[subsample, 0], src_points[subsample, 1],
              displacement[subsample, 0], displacement[subsample, 1],
              angles='xy', scale_units='xy', scale=1, color='red', alpha=0.6)

    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_aspect('equal')
    ax.set_title('Displacement Field\n(Red arrows show correction)', fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved grid visualization: {save_path}")
    plt.close()


def apply_grid_rectification(img, visualize=False, vis_path=None, smoothing=1.0):
    """
    Complete grid rectification pipeline.

    Args:
        img: Input image (RGB or grayscale)
        visualize: Whether to create visualization
        vis_path: Path to save visualization
        smoothing: RBF smoothing parameter

    Returns:
        Rectified image, src_points, dst_points
    """
    print("Applying grid rectification...")

    # Detect grid lines
    h_lines = detect_grid_lines_robust(img, axis='horizontal')
    v_lines = detect_grid_lines_robust(img, axis='vertical')

    if len(h_lines) < 3 or len(v_lines) < 3:
        print(f"  ✗ Not enough grid lines detected! (H={len(h_lines)}, V={len(v_lines)})")
        return img, None, None

    # Generate intersection points (actual detected positions)
    h_perfect = h_lines[0] + np.arange(len(h_lines)) * np.median(np.diff(h_lines))
    v_perfect = v_lines[0] + np.arange(len(v_lines)) * np.median(np.diff(v_lines))

    src_points = []
    dst_points = []

    for i, y_actual in enumerate(h_lines):
        for j, x_actual in enumerate(v_lines):
            src_points.append([x_actual, y_actual])
            dst_points.append([v_perfect[j], h_perfect[i]])

    src_points = np.array(src_points, dtype=np.float32)
    dst_points = np.array(dst_points, dtype=np.float32)

    # Subsample if too many points (for computational efficiency)
    max_points = 500
    if len(src_points) > max_points:
        indices = np.random.choice(len(src_points), max_points, replace=False)
        src_points = src_points[indices]
        dst_points = dst_points[indices]
        print(f"  Subsampled to {max_points} points for efficiency")

    print(f"  Using {len(src_points)} control points for rectification")

    # Visualize detection
    if visualize and vis_path:
        visualize_grid_detection(img, src_points, dst_points, h_lines, v_lines, vis_path)

    # Apply rectification
    rectified = rectify_image(img, src_points, dst_points, smoothing)

    print(f"  ✓ Grid rectification complete")

    return rectified, src_points, dst_points
