#!/usr/bin/env python3
"""
Improved corner detection using grid pattern boundary analysis.

Key insight: ECG grid has very specific 1mm and 5mm line patterns.
We can detect where this pattern exists vs where it doesn't (background).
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


def compute_local_grid_score(gray: np.ndarray, y: int, x: int, window_size: int = 100) -> float:
    """
    Compute grid pattern score for a local window using FFT.
    Higher score = stronger grid pattern = likely inside document.
    """
    h, w = gray.shape

    # Extract window (with bounds checking)
    y1 = max(0, y - window_size // 2)
    y2 = min(h, y + window_size // 2)
    x1 = max(0, x - window_size // 2)
    x2 = min(w, x + window_size // 2)

    window = gray[y1:y2, x1:x2]

    if window.shape[0] < 20 or window.shape[1] < 20:
        return 0.0

    # Compute 2D FFT
    fft = np.fft.fft2(window)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    # Look for peaks in mid-frequency range (grid lives here)
    # Grid spacing ~8 pixels/mm means frequency ~0.125 cycles/pixel
    cy, cx = magnitude.shape[0] // 2, magnitude.shape[1] // 2

    # Extract cross pattern (where grid peaks appear)
    h_band = magnitude[cy-3:cy+3, :]  # Horizontal frequency band
    v_band = magnitude[:, cx-3:cx+3]  # Vertical frequency band

    # Compute energy in frequency ranges corresponding to 1mm grid
    # Expected spacing: 6-12 pixels
    freq_range_min = window.shape[0] // 12  # Lower freq bound
    freq_range_max = window.shape[0] // 6   # Upper freq bound

    # Energy in horizontal grid frequencies
    h_slice = h_band[:, cx + freq_range_min:cx + freq_range_max]
    h_energy = np.sum(h_slice ** 2)

    # Energy in vertical grid frequencies
    v_slice = v_band[cy + freq_range_min:cy + freq_range_max, :]
    v_energy = np.sum(v_slice ** 2)

    # Total grid score
    score = (h_energy + v_energy) / window.size

    return score


def create_dense_grid_map(gray: np.ndarray, step: int = 20) -> np.ndarray:
    """
    Create a dense map of grid pattern strength across the entire image.

    Returns:
        Grid score map (same size as input, downsampled by step)
    """
    h, w = gray.shape
    grid_h = h // step
    grid_w = w // step

    grid_map = np.zeros((grid_h, grid_w))

    print(f"Computing grid strength map ({grid_h}x{grid_w} grid)...")

    for i in range(grid_h):
        for j in range(grid_w):
            y = i * step + step // 2
            x = j * step + step // 2

            score = compute_local_grid_score(gray, y, x, window_size=80)
            grid_map[i, j] = score

        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{grid_h} rows")

    return grid_map


def find_document_mask(grid_map: np.ndarray, threshold_percentile: float = 50) -> np.ndarray:
    """
    Threshold grid map to create binary mask of document region.
    """
    # Adaptive threshold based on percentile
    threshold = np.percentile(grid_map, threshold_percentile)

    # Create binary mask
    mask = (grid_map > threshold).astype(np.uint8) * 255

    # Morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

    # Fill holes
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)

    return mask


def extract_corners_from_mask(mask: np.ndarray, step: int) -> Optional[np.ndarray]:
    """
    Extract corner points from document mask.

    Returns:
        4 corners in original image coordinates [TL, TR, BR, BL]
    """
    # Find contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    largest = max(contours, key=cv2.contourArea)

    # Approximate as quadrilateral
    epsilon = 0.02 * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)

    if len(approx) == 4:
        corners = approx.reshape(4, 2)
    else:
        # Fit rotated rectangle
        rect = cv2.minAreaRect(largest)
        corners = cv2.boxPoints(rect).astype(np.float32)

    # Scale back to original image coordinates
    corners = corners * step

    # Order: TL, TR, BR, BL
    corners = order_corners(corners)

    return corners


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order corners as: top-left, top-right, bottom-right, bottom-left."""
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl], dtype=np.float32)


def refine_corners_subpixel(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Refine corner positions to subpixel accuracy using Harris corner detection
    in local neighborhoods.
    """
    refined = corners.copy()

    for i, corner in enumerate(corners):
        x, y = int(corner[0]), int(corner[1])

        # Extract local region
        window_size = 50
        y1 = max(0, y - window_size)
        y2 = min(gray.shape[0], y + window_size)
        x1 = max(0, x - window_size)
        x2 = min(gray.shape[1], x + window_size)

        window = gray[y1:y2, x1:x2]

        # Harris corner detection
        harris = cv2.cornerHarris(window, blockSize=5, ksize=3, k=0.04)

        # Find peak in local window
        if harris.size > 0:
            peak_y, peak_x = np.unravel_index(harris.argmax(), harris.shape)

            # Convert back to image coordinates
            refined[i, 0] = x1 + peak_x
            refined[i, 1] = y1 + peak_y

    return refined


def detect_corners_grid_boundary(image: np.ndarray, step: int = 20, debug: bool = False):
    """
    Main corner detection function using grid pattern boundary analysis.

    Args:
        image: Input image
        step: Grid resolution for sampling (smaller = more accurate but slower)
        debug: Return debug info

    Returns:
        (corners, debug_info) where corners is (4,2) array [TL, TR, BR, BL]
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    debug_info = {}

    # Step 1: Create dense grid strength map
    print("\nStep 1: Computing grid strength map...")
    grid_map = create_dense_grid_map(gray, step=step)
    debug_info['grid_map'] = grid_map
    print(f"  Grid map range: {grid_map.min():.2e} to {grid_map.max():.2e}")

    # Step 2: Threshold to create document mask
    print("\nStep 2: Creating document mask...")
    mask = find_document_mask(grid_map, threshold_percentile=40)
    debug_info['mask'] = mask

    # Step 3: Extract corners from mask
    print("\nStep 3: Extracting corners...")
    corners = extract_corners_from_mask(mask, step)

    if corners is None:
        print("  ✗ Failed to extract corners")
        return None, debug_info

    debug_info['corners_raw'] = corners.copy()
    print(f"  Raw corners: {corners.astype(int)}")

    # Step 4: Refine corners
    print("\nStep 4: Refining corners...")
    corners_refined = refine_corners_subpixel(gray, corners)
    debug_info['corners_refined'] = corners_refined
    print(f"  Refined corners: {corners_refined.astype(int)}")

    return corners_refined, debug_info


def visualize_results(image: np.ndarray, corners: np.ndarray, debug_info: dict, save_path: str):
    """Visualize detection results."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))

    # 1. Original + corners
    ax = axes[0, 0]
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title('Original + Detected Corners', fontweight='bold', fontsize=14)

    if corners is not None:
        colors = ['red', 'lime', 'blue', 'yellow']
        labels = ['TL', 'TR', 'BR', 'BL']
        for pt, color, label in zip(corners, colors, labels):
            ax.plot(pt[0], pt[1], 'o', color=color, markersize=15,
                   markeredgecolor='black', markeredgewidth=3)
            ax.text(pt[0], pt[1]-30, label, color=color, fontsize=14,
                   fontweight='bold', ha='center',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.8))

        polygon = plt.Polygon(corners, fill=False, edgecolor='cyan', linewidth=3)
        ax.add_patch(polygon)
    ax.axis('off')

    # 2. Grid strength map
    ax = axes[0, 1]
    if 'grid_map' in debug_info:
        im = ax.imshow(debug_info['grid_map'], cmap='jet', interpolation='bilinear')
        ax.set_title('Grid Strength Map', fontweight='bold', fontsize=14)
        plt.colorbar(im, ax=ax, fraction=0.046)
    ax.axis('off')

    # 3. Document mask
    ax = axes[0, 2]
    if 'mask' in debug_info:
        ax.imshow(debug_info['mask'], cmap='gray')
        ax.set_title('Document Mask', fontweight='bold', fontsize=14)
    ax.axis('off')

    # 4. Mask overlay
    ax = axes[1, 0]
    if 'mask' in debug_info:
        # Resize mask to match image
        mask_resized = cv2.resize(debug_info['mask'], (image.shape[1], image.shape[0]))
        overlay = image.copy()
        overlay[mask_resized > 0] = overlay[mask_resized > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        ax.imshow(cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_BGR2RGB))
        ax.set_title('Mask Overlay', fontweight='bold', fontsize=14)
    ax.axis('off')

    # 5. Corner comparison (raw vs refined)
    ax = axes[1, 1]
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title('Corner Refinement', fontweight='bold', fontsize=14)

    if 'corners_raw' in debug_info:
        raw = debug_info['corners_raw']
        polygon = plt.Polygon(raw, fill=False, edgecolor='red',
                            linewidth=2, linestyle='--', label='Raw')
        ax.add_patch(polygon)

    if corners is not None:
        polygon = plt.Polygon(corners, fill=False, edgecolor='lime',
                            linewidth=3, label='Refined')
        ax.add_patch(polygon)

    ax.legend()
    ax.axis('off')

    # 6. Info
    ax = axes[1, 2]
    ax.axis('off')
    ax.set_title('Detection Info', fontweight='bold', fontsize=14)

    if corners is not None:
        info_text = "Detected Corners:\n\n"
        for i, label in enumerate(['Top-Left', 'Top-Right', 'Bottom-Right', 'Bottom-Left']):
            info_text += f"{label}:\n  ({corners[i][0]:.1f}, {corners[i][1]:.1f})\n\n"
    else:
        info_text = "Detection failed"

    ax.text(0.1, 0.9, info_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='top', family='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved visualization: {save_path}")
    plt.close()


def main():
    # Test on distorted images
    data_root = Path('data/train')
    output_dir = Path('experiments/corner_detection_results')
    output_dir.mkdir(exist_ok=True)

    # Test on first 3 patients
    test_patients = sorted([d for d in data_root.iterdir() if d.is_dir()])[:3]

    for patient_dir in test_patients:
        patient_id = patient_dir.name
        image_path = patient_dir / f'{patient_id}-0003.png'

        if not image_path.exists():
            continue

        print(f"\n{'='*70}")
        print(f"Processing: {patient_id}-0003")
        print(f"{'='*70}")

        # Load image
        image = cv2.imread(str(image_path))
        print(f"Image size: {image.shape[1]} x {image.shape[0]}")

        # Detect corners
        corners, debug_info = detect_corners_grid_boundary(image, step=15, debug=True)

        if corners is not None:
            print(f"\n✓ SUCCESS! Detected corners:")
            for i, label in enumerate(['TL', 'TR', 'BR', 'BL']):
                print(f"  {label}: ({corners[i][0]:.1f}, {corners[i][1]:.1f})")
        else:
            print(f"\n✗ FAILED to detect corners")

        # Visualize
        output_path = output_dir / f'{patient_id}_0003_grid_boundary.png'
        visualize_results(image, corners, debug_info, str(output_path))


if __name__ == '__main__':
    main()
