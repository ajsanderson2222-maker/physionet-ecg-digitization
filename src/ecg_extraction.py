"""
ECG signal extraction from preprocessed images
Extracts time series data for each lead
"""

import numpy as np
import cv2
from scipy import signal, interpolate
from typing import Tuple, List, Dict, Optional
from baseline_detection import detect_lead_regions, detect_baseline_region
from lead_detection_ocr import detect_lead_regions_with_ocr
from lead_detection_layout import detect_lead_regions_layout


def extract_signal_trace(region_image: np.ndarray, baseline_y: float,
                         method: str = 'column_min', debug: bool = False) -> np.ndarray:
    """
    Extract ECG signal trace from a lead region

    Args:
        region_image: Cropped image of single lead
        baseline_y: Y-coordinate of zero baseline (local to region)
        method: Extraction method ('column_min', 'skeleton', 'center_of_mass')
        debug: Print debug info

    Returns:
        Signal trace as 1D array (y-coordinates relative to baseline)
    """
    # Convert to grayscale if needed
    if len(region_image.shape) == 3:
        gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = region_image.copy()

    height, width = gray.shape

    if method == 'column_min':
        # For each column, find the darkest pixel (closest to ECG trace)
        # This works well for clean images where ECG is the darkest element

        signal_trace = np.zeros(width)

        for col in range(width):
            column = gray[:, col]

            # Find dark pixels (ECG signal)
            dark_mask = column < 200

            if np.any(dark_mask):
                # Find the pixel closest to baseline among dark pixels
                dark_positions = np.where(dark_mask)[0]
                distances_to_baseline = np.abs(dark_positions - baseline_y)
                closest_idx = np.argmin(distances_to_baseline)
                signal_y = dark_positions[closest_idx]

                # Store relative to baseline
                signal_trace[col] = baseline_y - signal_y
            else:
                # No signal detected, assume baseline
                signal_trace[col] = 0

    elif method == 'skeleton':
        # Morphological skeleton - finds centerline of signal
        # More robust for thick/noisy traces

        # Binarize
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # Morphological thinning to get skeleton
        skeleton = cv2.ximgproc.thinning(binary)

        signal_trace = np.zeros(width)

        for col in range(width):
            column = skeleton[:, col]
            signal_pixels = np.where(column > 0)[0]

            if len(signal_pixels) > 0:
                # Use pixel closest to baseline
                distances = np.abs(signal_pixels - baseline_y)
                signal_y = signal_pixels[np.argmin(distances)]
                signal_trace[col] = baseline_y - signal_y
            else:
                signal_trace[col] = 0

    elif method == 'center_of_mass':
        # Center of mass of dark pixels in each column
        # Smoothest but may be less accurate for sharp peaks

        signal_trace = np.zeros(width)

        for col in range(width):
            column = gray[:, col]

            # Invert so dark = high value
            inverted = 255 - column

            # Threshold to get signal region
            mask = inverted > 50

            if np.any(mask):
                # Calculate center of mass
                positions = np.arange(height)
                weights = inverted[mask]
                weighted_positions = positions[mask] * weights
                com_y = np.sum(weighted_positions) / np.sum(weights)

                signal_trace[col] = baseline_y - com_y
            else:
                signal_trace[col] = 0

    else:
        raise ValueError(f"Unknown method: {method}")

    # Post-process: remove outliers and smooth
    signal_trace = remove_outliers(signal_trace)
    signal_trace = smooth_signal(signal_trace)

    if debug:
        print(f"  Extracted signal: {len(signal_trace)} samples")
        print(f"  Range: {signal_trace.min():.1f} to {signal_trace.max():.1f} pixels")

    return signal_trace


def remove_outliers(signal_input: np.ndarray, window_size: int = 5,
                   threshold: float = 3.0) -> np.ndarray:
    """
    Remove outliers from signal using median filter

    Args:
        signal_input: Input signal
        window_size: Window size for median filter
        threshold: Threshold in standard deviations

    Returns:
        Signal with outliers removed
    """
    # Calculate local median
    median_filtered = signal.medfilt(signal_input, kernel_size=window_size)

    # Calculate deviation from median
    deviation = np.abs(signal_input - median_filtered)

    # Identify outliers
    threshold_value = np.std(deviation) * threshold
    outliers = deviation > threshold_value

    # Replace outliers with median value
    cleaned = signal_input.copy()
    cleaned[outliers] = median_filtered[outliers]

    return cleaned


def smooth_signal(signal_input: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Smooth signal using Savitzky-Golay filter

    Args:
        signal_input: Input signal
        window_size: Window size (must be odd)

    Returns:
        Smoothed signal
    """
    if window_size % 2 == 0:
        window_size += 1

    window_size = min(window_size, len(signal_input) // 2 * 2 - 1)
    window_size = max(3, window_size)

    try:
        smoothed = signal.savgol_filter(signal_input, window_size, polyorder=2)
        return smoothed
    except:
        # Fallback to simple moving average
        kernel = np.ones(window_size) / window_size
        return np.convolve(signal_input, kernel, mode='same')


def pixels_to_millivolts(signal_pixels: np.ndarray, mv_to_pixel: float) -> np.ndarray:
    """
    Convert pixel values to millivolts

    Args:
        signal_pixels: Signal in pixels (relative to baseline)
        mv_to_pixel: Calibration factor (pixels per millivolt)

    Returns:
        Signal in millivolts
    """
    return signal_pixels / mv_to_pixel * 10.0


def extract_all_leads(image: np.ndarray, grid_result: dict,
                     original_image: Optional[np.ndarray] = None,
                     detection_method: str = 'layout',
                     debug: bool = False) -> Dict:
    """
    Extract ECG signals from all leads in the image

    Args:
        image: Image used for grid detection (can be heavily preprocessed)
        grid_result: Grid detection results
        original_image: Original image with visible ECG traces (if None, uses image)
        detection_method: Lead detection method ('layout', 'ocr', 'grid')
        debug: Print debug info

    Returns:
        Dictionary mapping lead names to signal data
    """
    # Use original image for signal extraction if provided
    extraction_image = original_image if original_image is not None else image

    # Detect lead regions based on method
    if detection_method == 'layout':
        if debug:
            print("Using layout-based lead detection...")
        regions = detect_lead_regions_layout(extraction_image, grid_result, debug=debug)

    elif detection_method == 'ocr':
        if debug:
            print("Attempting OCR-based lead detection...")
        regions = detect_lead_regions_with_ocr(extraction_image, grid_result, debug=debug)

        if len(regions) == 0:
            if debug:
                print("OCR failed, falling back to layout detection")
            regions = detect_lead_regions_layout(extraction_image, grid_result, debug=debug)

    else:  # grid-based
        regions = detect_lead_regions(image, grid_result, debug=debug)

    if len(regions) == 0:
        if debug:
            print("Failed to detect lead regions")
        return {}

    mv_to_pixel = grid_result.get('mv_to_pixel', 78.0)

    # Extract signals for each lead
    lead_signals = {}

    for region in regions:
        lead_name = region['lead_name']
        y_start = region['y_start']
        y_end = region['y_end']
        x_start = region['x_start']
        x_end = region['x_end']

        # Extract region from EXTRACTION image (original), not grid-detection image
        region_image = extraction_image[y_start:y_end, x_start:x_end]

        if region_image.size == 0:
            continue

        try:
            # Detect baseline
            baseline_local, confidence = detect_baseline_region(region_image,
                                                               method='histogram',
                                                               debug=False)

            # Extract signal trace
            signal_pixels = extract_signal_trace(region_image, baseline_local,
                                                method='column_min', debug=False)

            # Convert to millivolts
            signal_mv = pixels_to_millivolts(signal_pixels, mv_to_pixel)

            # Calculate time axis (assuming standard 25 mm/s paper speed)
            # Standard ECG: 25 mm/s = 0.04s per mm
            # Grid: 1mm = pixels_per_mm from calibration
            pixels_per_mm = mv_to_pixel / 10.0
            mm_per_second = 25.0
            pixels_per_second = pixels_per_mm * mm_per_second
            time_per_pixel = 1.0 / pixels_per_second
            time_axis = np.arange(len(signal_mv)) * time_per_pixel

            lead_signals[lead_name] = {
                'signal_mv': signal_mv,
                'signal_pixels': signal_pixels,
                'time_seconds': time_axis,
                'baseline_y': y_start + baseline_local,
                'baseline_confidence': confidence,
                'region_bounds': (y_start, y_end, x_start, x_end),
                'is_rhythm_strip': region['is_rhythm_strip']
            }

            if debug:
                print(f"{lead_name:12s}: {len(signal_mv)} samples, "
                      f"range [{signal_mv.min():.2f}, {signal_mv.max():.2f}] mV, "
                      f"duration {time_axis[-1]:.2f}s")

        except Exception as e:
            if debug:
                print(f"{lead_name:12s}: FAILED - {e}")
            continue

    if debug:
        print(f"\nSuccessfully extracted {len(lead_signals)}/{len(regions)} leads")

    return lead_signals


def visualize_extraction(image: np.ndarray, lead_signals: Dict,
                        save_path: str, max_size_mb: float = 4.0):
    """
    Create visualization showing extracted signals overlaid on image

    Args:
        image: Original ECG image
        lead_signals: Extracted signal data
        save_path: Path to save visualization
        max_size_mb: Maximum file size in MB
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(1, 1, figsize=(20, 12))

    # Show image
    if len(image.shape) == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap='gray')

    # Draw extracted signals
    colors = plt.cm.rainbow(np.linspace(0, 1, len(lead_signals)))

    for (lead_name, data), color in zip(lead_signals.items(), colors):
        y_start, y_end, x_start, x_end = data['region_bounds']
        baseline_y = data['baseline_y']
        signal_pixels = data['signal_pixels']

        # Draw baseline
        ax.plot([x_start, x_end], [baseline_y, baseline_y],
               color=color, linewidth=1, linestyle='--', alpha=0.6)

        # Draw extracted signal
        x_coords = np.arange(x_start, x_start + len(signal_pixels))
        y_coords = baseline_y - signal_pixels
        ax.plot(x_coords, y_coords, color=color, linewidth=2, alpha=0.8)

        # Draw region boundary
        rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                        fill=False, edgecolor=color, linewidth=1, linestyle=':', alpha=0.3)
        ax.add_patch(rect)

        # Label
        ax.text(x_start + 10, y_start + 20, lead_name,
               color=color, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    ax.set_title(f"ECG Signal Extraction - {len(lead_signals)} leads", fontsize=16)
    ax.axis('off')

    plt.tight_layout()

    # Save with appropriate DPI
    dpi = 100
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()

    # Check file size and resize if needed
    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)

    if file_size_mb > max_size_mb:
        dpi = int(dpi * (max_size_mb / file_size_mb) * 0.9)

        fig, ax = plt.subplots(1, 1, figsize=(20, 12))

        if len(image.shape) == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image, cmap='gray')

        for (lead_name, data), color in zip(lead_signals.items(), colors):
            y_start, y_end, x_start, x_end = data['region_bounds']
            baseline_y = data['baseline_y']
            signal_pixels = data['signal_pixels']

            ax.plot([x_start, x_end], [baseline_y, baseline_y],
                   color=color, linewidth=1, linestyle='--', alpha=0.6)

            x_coords = np.arange(x_start, x_start + len(signal_pixels))
            y_coords = baseline_y - signal_pixels
            ax.plot(x_coords, y_coords, color=color, linewidth=2, alpha=0.8)

        ax.set_title(f"ECG Signal Extraction - {len(lead_signals)} leads", fontsize=16)
        ax.axis('off')

        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()

        file_size_mb = os.path.getsize(save_path) / (1024**2)

    return file_size_mb
