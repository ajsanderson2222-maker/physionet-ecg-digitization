#!/usr/bin/env python3
"""
Classical CV approach to detect ECG document corners in distorted images

Combines multiple techniques:
1. FFT-based grid detection to find document region
2. Edge detection + contour finding
3. Hough line detection for document edges
4. Grid pattern boundary analysis
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import signal, ndimage
from typing import Tuple, List, Optional
import matplotlib.patches as patches


def detect_grid_strength_map(gray: np.ndarray, window_size: int = 64, stride: int = 32) -> np.ndarray:
    """
    Create a heatmap of grid pattern strength across the image using FFT.
    Strong grid = likely document region, weak grid = background.

    Args:
        gray: Grayscale image
        window_size: Size of sliding window
        stride: Stride for sliding window

    Returns:
        Grid strength map (downsampled)
    """
    h, w = gray.shape
    out_h = (h - window_size) // stride + 1
    out_w = (w - window_size) // stride + 1
    strength_map = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):
            y = i * stride
            x = j * stride
            window = gray[y:y+window_size, x:x+window_size]

            # Compute 2D FFT
            fft = np.fft.fft2(window)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.abs(fft_shift)

            # Grid pattern creates strong peaks away from DC
            # Look at mid-frequency range (where 1mm grid lives)
            center = window_size // 2
            freq_range = slice(center - 20, center + 20)

            # Compute energy in cross pattern (horizontal + vertical frequencies)
            h_energy = np.sum(magnitude[center-2:center+2, :])  # Horizontal lines
            v_energy = np.sum(magnitude[:, center-2:center+2])  # Vertical lines

            # Grid strength is the combined energy
            strength_map[i, j] = h_energy + v_energy

    # Normalize
    strength_map = (strength_map - strength_map.min()) / (strength_map.max() - strength_map.min() + 1e-8)

    return strength_map


def find_document_contour(gray: np.ndarray, strength_map: np.ndarray, stride: int = 32) -> Optional[np.ndarray]:
    """
    Find document boundary contour from grid strength map.

    Returns:
        Contour points in original image coordinates, or None
    """
    # Threshold strength map to find document region
    _, binary = cv2.threshold((strength_map * 255).astype(np.uint8), 127, 255, cv2.THRESH_BINARY)

    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # Scale back to original image coordinates
    largest_contour = largest_contour * stride

    return largest_contour


def find_corners_from_contour(contour: np.ndarray) -> np.ndarray:
    """
    Approximate contour as quadrilateral and extract corners.

    Returns:
        4 corner points as (4, 2) array in order: TL, TR, BR, BL
    """
    # Approximate contour as polygon
    epsilon = 0.02 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)

    # If we got exactly 4 points, use them
    if len(approx) == 4:
        corners = approx.reshape(4, 2)
    else:
        # Otherwise fit a rotated rectangle
        rect = cv2.minAreaRect(contour)
        corners = cv2.boxPoints(rect).astype(np.float32)

    # Order corners: TL, TR, BR, BL
    corners = order_corners(corners)

    return corners


def order_corners(pts: np.ndarray) -> np.ndarray:
    """
    Order corner points as: top-left, top-right, bottom-right, bottom-left.
    """
    # Sum and diff to find corners
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    tl = pts[np.argmin(s)]      # Smallest sum = top-left
    br = pts[np.argmax(s)]      # Largest sum = bottom-right
    tr = pts[np.argmin(diff)]   # Smallest diff = top-right
    bl = pts[np.argmax(diff)]   # Largest diff = bottom-left

    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_corners_canny_contour(gray: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect corners using Canny edge detection + contour finding.

    Returns:
        4 corners as (4, 2) array, or None
    """
    # Apply Canny edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Dilate to connect nearby edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    # Get largest contour
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract corners
    corners = find_corners_from_contour(largest_contour)

    return corners


def detect_corners_hough_lines(gray: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect corners by finding document edges using Hough line detection,
    then computing their intersections.

    Returns:
        4 corners as (4, 2) array, or None
    """
    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # Detect lines
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)

    if lines is None or len(lines) < 4:
        return None

    # Separate into horizontal and vertical lines
    horizontal_lines = []
    vertical_lines = []

    for line in lines:
        rho, theta = line[0]
        # Horizontal: theta near 0 or pi
        # Vertical: theta near pi/2
        if abs(theta) < np.pi/4 or abs(theta - np.pi) < np.pi/4:
            horizontal_lines.append((rho, theta))
        elif abs(theta - np.pi/2) < np.pi/4:
            vertical_lines.append((rho, theta))

    if len(horizontal_lines) < 2 or len(vertical_lines) < 2:
        return None

    # Sort lines by rho to get extremes
    horizontal_lines.sort(key=lambda x: x[0])
    vertical_lines.sort(key=lambda x: x[0])

    # Take top/bottom horizontal, left/right vertical
    top_line = horizontal_lines[0]
    bottom_line = horizontal_lines[-1]
    left_line = vertical_lines[0]
    right_line = vertical_lines[-1]

    # Compute intersections
    def line_intersection(line1, line2):
        rho1, theta1 = line1
        rho2, theta2 = line2

        A = np.array([[np.cos(theta1), np.sin(theta1)],
                      [np.cos(theta2), np.sin(theta2)]])
        b = np.array([rho1, rho2])

        try:
            pt = np.linalg.solve(A, b)
            return pt
        except:
            return None

    tl = line_intersection(top_line, left_line)
    tr = line_intersection(top_line, right_line)
    br = line_intersection(bottom_line, right_line)
    bl = line_intersection(bottom_line, left_line)

    if any(pt is None for pt in [tl, tr, br, bl]):
        return None

    corners = np.array([tl, tr, br, bl], dtype=np.float32)

    return corners


def detect_corners_combined(image: np.ndarray, debug: bool = False) -> Tuple[Optional[np.ndarray], dict]:
    """
    Detect document corners using multiple methods and combine results.

    Args:
        image: Input image (color or grayscale)
        debug: If True, return debug visualizations

    Returns:
        (corners, debug_info)
        corners: (4, 2) array of corner points [TL, TR, BR, BL], or None
        debug_info: dict with intermediate results for visualization
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    debug_info = {}

    # Method 1: Grid strength map + contour
    print("Method 1: Grid strength map analysis...")
    strength_map = detect_grid_strength_map(gray, window_size=64, stride=32)
    debug_info['strength_map'] = strength_map

    contour = find_document_contour(gray, strength_map, stride=32)
    if contour is not None:
        corners_grid = find_corners_from_contour(contour)
        debug_info['contour'] = contour
        debug_info['corners_grid'] = corners_grid
        print(f"  ✓ Found corners: {corners_grid.astype(int)}")
    else:
        corners_grid = None
        print("  ✗ Failed")

    # Method 2: Canny + contour
    print("Method 2: Canny edge detection...")
    corners_canny = detect_corners_canny_contour(gray)
    if corners_canny is not None:
        debug_info['corners_canny'] = corners_canny
        print(f"  ✓ Found corners: {corners_canny.astype(int)}")
    else:
        print("  ✗ Failed")

    # Method 3: Hough lines
    print("Method 3: Hough line detection...")
    corners_hough = detect_corners_hough_lines(gray)
    if corners_hough is not None:
        debug_info['corners_hough'] = corners_hough
        print(f"  ✓ Found corners: {corners_hough.astype(int)}")
    else:
        print("  ✗ Failed")

    # Combine results (average if multiple methods succeeded)
    valid_corners = []
    for corners in [corners_grid, corners_canny, corners_hough]:
        if corners is not None:
            valid_corners.append(corners)

    if len(valid_corners) == 0:
        return None, debug_info

    # Average the valid corner detections
    final_corners = np.mean(valid_corners, axis=0).astype(np.float32)
    debug_info['final_corners'] = final_corners
    debug_info['num_methods'] = len(valid_corners)

    print(f"\n✓ Final corners (averaged from {len(valid_corners)} methods):")
    print(f"  TL: {final_corners[0].astype(int)}")
    print(f"  TR: {final_corners[1].astype(int)}")
    print(f"  BR: {final_corners[2].astype(int)}")
    print(f"  BL: {final_corners[3].astype(int)}")

    return final_corners, debug_info


def visualize_corner_detection(image: np.ndarray, corners: np.ndarray, debug_info: dict, save_path: str):
    """
    Visualize corner detection results.
    """
    fig = plt.figure(figsize=(20, 12))

    # Create grid layout
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # 1. Original image with final corners
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax1.set_title('Original Image + Detected Corners', fontweight='bold', fontsize=14)

    if corners is not None:
        colors = ['red', 'lime', 'blue', 'yellow']
        labels = ['TL', 'TR', 'BR', 'BL']
        for i, (pt, color, label) in enumerate(zip(corners, colors, labels)):
            ax1.plot(pt[0], pt[1], 'o', color=color, markersize=15,
                    markeredgecolor='black', markeredgewidth=3)
            ax1.text(pt[0], pt[1]-20, label, color=color, fontsize=14,
                    fontweight='bold', ha='center',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.8))

        # Draw polygon
        polygon = plt.Polygon(corners, fill=False, edgecolor='cyan', linewidth=3)
        ax1.add_patch(polygon)
    ax1.axis('off')

    # 2. Grid strength map
    ax2 = fig.add_subplot(gs[0, 1])
    if 'strength_map' in debug_info:
        im = ax2.imshow(debug_info['strength_map'], cmap='hot', interpolation='bilinear')
        ax2.set_title('Grid Pattern Strength (FFT)', fontweight='bold', fontsize=14)
        plt.colorbar(im, ax=ax2, fraction=0.046)
    ax2.axis('off')

    # 3. Method comparison
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax3.set_title('Method Comparison', fontweight='bold', fontsize=14)

    method_colors = {'corners_grid': 'red', 'corners_canny': 'green', 'corners_hough': 'blue'}
    method_names = {'corners_grid': 'Grid', 'corners_canny': 'Canny', 'corners_hough': 'Hough'}

    for key, color in method_colors.items():
        if key in debug_info:
            pts = debug_info[key]
            polygon = plt.Polygon(pts, fill=False, edgecolor=color,
                                linewidth=2, linestyle='--', label=method_names[key])
            ax3.add_patch(polygon)

    if corners is not None:
        polygon = plt.Polygon(corners, fill=False, edgecolor='cyan',
                            linewidth=3, label='Final (avg)')
        ax3.add_patch(polygon)

    ax3.legend(loc='upper right')
    ax3.axis('off')

    # 4. Contour visualization
    ax4 = fig.add_subplot(gs[1, 0])
    if 'contour' in debug_info:
        vis = image.copy()
        cv2.drawContours(vis, [debug_info['contour']], -1, (0, 255, 0), 3)
        ax4.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax4.set_title('Grid Boundary Contour', fontweight='bold', fontsize=14)
    ax4.axis('off')

    # 5. Individual method corners
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.axis('off')
    ax5.set_title('Corner Coordinates', fontweight='bold', fontsize=14)

    text_lines = []
    if corners is not None:
        text_lines.append("Final Corners (averaged):")
        for i, label in enumerate(['TL', 'TR', 'BR', 'BL']):
            text_lines.append(f"  {label}: ({corners[i][0]:.1f}, {corners[i][1]:.1f})")
        text_lines.append(f"\nAveraged from {debug_info.get('num_methods', 0)} methods")
    else:
        text_lines.append("No corners detected")

    ax5.text(0.1, 0.9, '\n'.join(text_lines), transform=ax5.transAxes,
            fontsize=12, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 6. Stats
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis('off')
    ax6.set_title('Detection Statistics', fontweight='bold', fontsize=14)

    stats_lines = [
        f"Image size: {image.shape[1]} x {image.shape[0]}",
        f"",
        f"Methods succeeded:",
    ]

    for key, name in method_names.items():
        if key in debug_info:
            stats_lines.append(f"  ✓ {name}")
        else:
            stats_lines.append(f"  ✗ {name}")

    ax6.text(0.1, 0.9, '\n'.join(stats_lines), transform=ax6.transAxes,
            fontsize=12, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {save_path}")
    plt.close()


def main():
    # Test on a few distorted images
    data_root = Path('data/train')
    output_dir = Path('experiments/corner_detection_results')
    output_dir.mkdir(exist_ok=True)

    # Test on first 3 patients, using -0003 (moderately distorted)
    test_patients = sorted([d for d in data_root.iterdir() if d.is_dir()])[:3]

    for patient_dir in test_patients:
        patient_id = patient_dir.name
        image_path = patient_dir / f'{patient_id}-0003.png'

        if not image_path.exists():
            continue

        print(f"\n{'='*60}")
        print(f"Processing: {patient_id}-0003")
        print(f"{'='*60}")

        # Load image
        image = cv2.imread(str(image_path))

        # Detect corners
        corners, debug_info = detect_corners_combined(image, debug=True)

        # Visualize
        output_path = output_dir / f'{patient_id}_0003_corners.png'
        visualize_corner_detection(image, corners, debug_info, str(output_path))

    print(f"\n\n{'='*60}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
