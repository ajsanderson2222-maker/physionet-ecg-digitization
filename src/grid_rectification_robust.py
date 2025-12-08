#!/usr/bin/env python3
"""
Robust Grid Rectification (Stage 1) - Improved Version

Improvements:
1. Morphological filtering to isolate grid lines from ECG traces
2. Hough transform for robust line detection
3. Line thickness filtering (grid lines are thin)
4. Outlier displacement filtering
5. Adaptive smoothing
"""

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
import matplotlib.pyplot as plt


def isolate_grid_lines(img):
    """
    Isolate grid lines from ECG traces using morphological operations.

    Grid lines: thin, straight, regular spacing
    ECG traces: thicker, curved, variable
    """
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    # Invert (grid lines become white)
    inverted = 255 - gray

    # Threshold to get lines
    _, binary = cv2.threshold(inverted, 30, 255, cv2.THRESH_BINARY)

    # Morphological opening to remove thin ECG traces
    # Grid lines survive because they're continuous across the image
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))  # Horizontal
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))  # Vertical

    horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_h)
    vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_v)

    # Combine
    grid_lines = cv2.bitwise_or(horizontal_lines, vertical_lines)

    # Additional filtering: use morphological erosion to thin lines
    kernel_thin = np.ones((2, 2), np.uint8)
    grid_lines_thin = cv2.erode(grid_lines, kernel_thin, iterations=1)

    return grid_lines_thin


def detect_lines_hough(binary_img, axis='horizontal', min_line_length=200):
    """
    Detect lines using Hough transform.

    Args:
        binary_img: Binary image with white lines
        axis: 'horizontal' or 'vertical'
        min_line_length: Minimum line length in pixels

    Returns:
        Array of line positions (y for horizontal, x for vertical)
    """
    # Hough Line Transform
    lines = cv2.HoughLinesP(
        binary_img,
        rho=1,
        theta=np.pi/180 if axis == 'horizontal' else np.pi/2,
        threshold=100,
        minLineLength=min_line_length,
        maxLineGap=20
    )

    if lines is None:
        return np.array([])

    # Extract line positions
    positions = []
    for line in lines:
        x1, y1, x2, y2 = line[0]

        if axis == 'horizontal':
            # Check if line is roughly horizontal
            if abs(y2 - y1) < 10:  # Max vertical deviation
                positions.append((y1 + y2) / 2)
        else:
            # Check if line is roughly vertical
            if abs(x2 - x1) < 10:  # Max horizontal deviation
                positions.append((x1 + x2) / 2)

    if not positions:
        return np.array([])

    # Cluster nearby positions (within 3 pixels)
    positions = np.array(sorted(positions))
    clustered = [positions[0]]

    for pos in positions[1:]:
        if pos - clustered[-1] > 3:  # New cluster
            clustered.append(pos)
        else:  # Same cluster, average
            clustered[-1] = (clustered[-1] + pos) / 2

    return np.array(clustered)


def detect_grid_lines_robust(img, axis='horizontal', expected_spacing_mm=1.0, dpi=300):
    """
    Robust grid line detection using morphological filtering + Hough transform.

    Args:
        img: RGB or grayscale image
        axis: 'horizontal' or 'vertical'
        expected_spacing_mm: Expected grid spacing in mm
        dpi: Image DPI

    Returns:
        Array of line positions in pixels
    """
    # Isolate grid lines from traces
    grid_binary = isolate_grid_lines(img)

    # Detect lines using Hough transform
    h, w = img.shape[:2]
    min_length = w * 0.6 if axis == 'horizontal' else h * 0.6  # Line must span 60% of image

    lines = detect_lines_hough(grid_binary, axis=axis, min_line_length=int(min_length))

    if len(lines) == 0:
        print(f"  ⚠ Warning: No {axis} lines detected with Hough, falling back to projection")
        # Fallback to projection method
        return detect_lines_projection(img, axis, expected_spacing_mm, dpi)

    # Filter by regular spacing (grid lines should be evenly spaced)
    if len(lines) > 2:
        spacings = np.diff(lines)
        median_spacing = np.median(spacings)

        # Keep lines with spacing close to median (within 50%)
        filtered_lines = [lines[0]]
        for i, line_pos in enumerate(lines[1:]):
            spacing = line_pos - filtered_lines[-1]
            if 0.5 * median_spacing < spacing < 1.5 * median_spacing:
                filtered_lines.append(line_pos)

        lines = np.array(filtered_lines)

    return lines


def detect_lines_projection(img, axis='horizontal', expected_spacing_mm=1.0, dpi=300):
    """Fallback projection-based detection."""
    from scipy import signal

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    expected_spacing_px = int(expected_spacing_mm * dpi / 25.4)

    if axis == 'horizontal':
        projection = gray.mean(axis=1)
    else:
        projection = gray.mean(axis=0)

    window_size = max(3, expected_spacing_px // 4)
    if window_size % 2 == 0:
        window_size += 1
    projection_smooth = signal.medfilt(projection, window_size)

    peaks, _ = signal.find_peaks(
        -projection_smooth,
        distance=expected_spacing_px // 2,
        prominence=2
    )

    return peaks


def filter_outlier_displacements(src_points, dst_points, threshold_percentile=95):
    """
    Filter out control points with outlier displacements.

    Args:
        src_points: Nx2 source points
        dst_points: Nx2 destination points
        threshold_percentile: Keep points below this percentile of displacement

    Returns:
        Filtered src_points, dst_points
    """
    # Compute displacements
    displacements = np.linalg.norm(dst_points - src_points, axis=1)

    # Find threshold
    threshold = np.percentile(displacements, threshold_percentile)

    # Filter
    mask = displacements <= threshold

    print(f"  Filtered {(~mask).sum()} outlier points (displacement > {threshold:.1f}px)")
    print(f"  Kept {mask.sum()} / {len(mask)} control points")

    return src_points[mask], dst_points[mask]


def compute_rbf_warp(src_points, dst_points, img_shape, smoothing=10.0):
    """
    Compute RBF warp with adaptive smoothing.

    Args:
        smoothing: Higher = smoother warp, less exact (10-50 recommended)
    """
    h, w = img_shape[:2]

    # Create RBF interpolators
    rbf_x = RBFInterpolator(src_points, dst_points[:, 0],
                            smoothing=smoothing, kernel='thin_plate_spline')
    rbf_y = RBFInterpolator(src_points, dst_points[:, 1],
                            smoothing=smoothing, kernel='thin_plate_spline')

    # Create mesh grid
    y_coords, x_coords = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    pixel_coords = np.stack([x_coords.ravel(), y_coords.ravel()], axis=1).astype(np.float32)

    print(f"  Computing RBF warp (smoothing={smoothing})...")
    warped_x = rbf_x(pixel_coords).reshape(h, w).astype(np.float32)
    warped_y = rbf_y(pixel_coords).reshape(h, w).astype(np.float32)

    return warped_x, warped_y


def rectify_image(img, src_points, dst_points, smoothing=10.0):
    """Apply grid rectification with outlier filtering."""

    # Filter outlier displacements
    src_filtered, dst_filtered = filter_outlier_displacements(src_points, dst_points)

    if len(src_filtered) < 10:
        print("  ✗ Too few control points after filtering, skipping rectification")
        return img

    # Compute warp
    map_x, map_y = compute_rbf_warp(src_filtered, dst_filtered, img.shape, smoothing)

    # Apply warp
    rectified = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    return rectified


def visualize_grid_detection(img, grid_binary, src_points, dst_points, h_lines, v_lines, save_path):
    """Visualize improved grid detection."""

    fig, axes = plt.subplots(2, 2, figsize=(20, 20))

    # 1. Isolated grid lines
    ax = axes[0, 0]
    ax.imshow(grid_binary, cmap='gray')
    ax.set_title('Isolated Grid Lines\n(After Morphological Filtering)',
                fontsize=14, fontweight='bold')
    ax.axis('off')

    # 2. Original with detected lines
    ax = axes[0, 1]
    ax.imshow(img, cmap='gray' if len(img.shape) == 2 else None)

    # Draw detected lines
    for y in h_lines[::5]:
        ax.axhline(y, color='red', alpha=0.4, linewidth=1)
    for x in v_lines[::5]:
        ax.axvline(x, color='blue', alpha=0.4, linewidth=1)

    # Sample points
    sample_idx = np.random.choice(len(src_points), min(100, len(src_points)), replace=False)
    ax.scatter(src_points[sample_idx, 0], src_points[sample_idx, 1],
               c='lime', s=15, alpha=0.6, marker='o')

    ax.set_title(f'Detected Grid\n({len(h_lines)} H × {len(v_lines)} V = {len(src_points)} points)',
                fontsize=14, fontweight='bold')
    ax.axis('off')

    # 3. Displacement histogram
    ax = axes[1, 0]
    displacements = np.linalg.norm(dst_points - src_points, axis=1)
    ax.hist(displacements, bins=50, color='steelblue', alpha=0.7)
    ax.axvline(np.percentile(displacements, 95), color='red', linestyle='--',
               label='95th percentile (outlier threshold)')
    ax.set_xlabel('Displacement (pixels)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Displacement Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # 4. Displacement field (filtered)
    ax = axes[1, 1]
    displacement_vec = dst_points - src_points

    # Filter to show only reasonable displacements
    threshold = np.percentile(displacements, 95)
    mask = displacements <= threshold

    subsample = slice(None, None, max(1, mask.sum() // 50))
    ax.quiver(src_points[mask][subsample, 0], src_points[mask][subsample, 1],
              displacement_vec[mask][subsample, 0], displacement_vec[mask][subsample, 1],
              angles='xy', scale_units='xy', scale=1, color='red', alpha=0.6)

    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_aspect('equal')
    ax.set_title('Filtered Displacement Field\n(Outliers removed)',
                fontsize=14, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved grid visualization: {save_path}")
    plt.close()


def apply_grid_rectification(img, visualize=False, vis_path=None, smoothing=20.0):
    """
    Complete robust grid rectification pipeline.

    Args:
        img: Input image (RGB or grayscale)
        visualize: Whether to create visualization
        vis_path: Path to save visualization
        smoothing: RBF smoothing (higher = smoother, 10-50 recommended)

    Returns:
        Rectified image, src_points, dst_points
    """
    print("Applying robust grid rectification...")

    # Isolate grid for visualization
    grid_binary = isolate_grid_lines(img)

    # Detect grid lines using improved method
    h_lines = detect_grid_lines_robust(img, axis='horizontal')
    v_lines = detect_grid_lines_robust(img, axis='vertical')

    print(f"  Detected {len(h_lines)} horizontal lines, {len(v_lines)} vertical lines")

    if len(h_lines) < 3 or len(v_lines) < 3:
        print(f"  ✗ Not enough grid lines detected!")
        return img, None, None

    # Generate perfect grid
    h_spacing = np.median(np.diff(h_lines))
    v_spacing = np.median(np.diff(v_lines))

    h_perfect = h_lines[0] + np.arange(len(h_lines)) * h_spacing
    v_perfect = v_lines[0] + np.arange(len(v_lines)) * v_spacing

    # Create control points
    src_points = []
    dst_points = []

    for i, y_actual in enumerate(h_lines):
        for j, x_actual in enumerate(v_lines):
            src_points.append([x_actual, y_actual])
            dst_points.append([v_perfect[j], h_perfect[i]])

    src_points = np.array(src_points, dtype=np.float32)
    dst_points = np.array(dst_points, dtype=np.float32)

    # Subsample if too many
    max_points = 500
    if len(src_points) > max_points:
        indices = np.random.choice(len(src_points), max_points, replace=False)
        src_points = src_points[indices]
        dst_points = dst_points[indices]
        print(f"  Subsampled to {max_points} points")

    # Visualize
    if visualize and vis_path:
        visualize_grid_detection(img, grid_binary, src_points, dst_points,
                                h_lines, v_lines, vis_path)

    # Apply rectification with filtering
    rectified = rectify_image(img, src_points, dst_points, smoothing)

    print(f"  ✓ Robust grid rectification complete")

    return rectified, src_points, dst_points
