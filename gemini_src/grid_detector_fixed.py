"""
Fixed grid detector that ensures same line type (1mm) in both directions
"""

import numpy as np
import cv2
from scipy import signal
from typing import Tuple, List, Optional


def detect_grid_lines_1mm(image: np.ndarray, direction: str = 'horizontal',
                          debug: bool = False) -> Tuple[float, List[int]]:
    """
    Detect 1mm grid lines using FFT

    Args:
        image: Grayscale or color image
        direction: 'horizontal' or 'vertical'
        debug: Print debug info

    Returns:
        (spacing_in_pixels, line_positions)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Create projection
    if direction == 'horizontal':
        projection = np.mean(gray, axis=1)  # Average across width
    else:
        projection = np.mean(gray, axis=0)  # Average across height

    # Remove DC component
    projection = projection - np.mean(projection)

    # Apply window function
    window = signal.windows.hann(len(projection))
    projection_windowed = projection * window

    # Compute FFT
    fft = np.fft.rfft(projection_windowed)
    freqs = np.fft.rfftfreq(len(projection_windowed))
    magnitude = np.abs(fft)

    # Find all significant peaks
    peak_indices = signal.find_peaks(magnitude[1:],
                                     height=np.max(magnitude) * 0.05,
                                     distance=2)[0] + 1

    if len(peak_indices) == 0:
        return 0, []

    # Convert peaks to spacings
    candidate_spacings = []
    for peak_idx in peak_indices:
        freq = freqs[peak_idx]
        if freq == 0:
            continue
        spacing = 1.0 / freq

        # We want 1mm lines which should be 5-12 pixels typically
        # (grid can vary but usually ~8 px/mm)
        # Reject spacings that are clearly 5mm lines (> 20 px)
        if 4 < spacing < 20:  # 1mm lines
            candidate_spacings.append((spacing, peak_idx))
        elif spacing >= 20:  # Could be 5mm lines
            # Convert to 1mm equivalent
            mm_5_spacing = spacing
            mm_1_spacing = mm_5_spacing / 5.0
            if 4 < mm_1_spacing < 20:
                candidate_spacings.append((mm_1_spacing, peak_idx))

    if len(candidate_spacings) == 0:
        # Fall back to strongest peak
        best_peak_idx = peak_indices[np.argmax(magnitude[peak_indices])]
        freq = freqs[best_peak_idx]
        spacing = 1.0 / freq if freq > 0 else 0

        # If this is a 5mm spacing, convert to 1mm
        if spacing > 20:
            spacing = spacing / 5.0
    else:
        # Choose spacing with strongest peak
        best_spacing, best_peak_idx = max(candidate_spacings,
                                          key=lambda x: magnitude[peak_indices[0] if x[1] not in peak_indices else np.where(peak_indices == x[1])[0][0]])
        spacing = best_spacing

    # Refine with autocorrelation
    if spacing > 0:
        autocorr = signal.correlate(projection, projection, mode='same')
        autocorr = autocorr[len(autocorr)//2:]

        autocorr_peaks = signal.find_peaks(autocorr,
                                           height=np.max(autocorr) * 0.3,
                                           distance=int(spacing * 0.8))[0]

        if len(autocorr_peaks) > 1:
            spacing_refined = np.median(np.diff(autocorr_peaks))
            spacing = spacing_refined

    # Detect line positions
    line_positions = []
    if spacing > 0:
        # Use peak detection on projection
        # Lines appear as valleys (dark) in the original projection
        line_positions = signal.find_peaks(-projection,
                                          distance=int(spacing * 0.7),
                                          prominence=np.std(projection) * 0.3)[0]

    if debug:
        print(f"{direction.capitalize()} grid (1mm lines):")
        print(f"  Spacing: {spacing:.2f} pixels")
        print(f"  Lines detected: {len(line_positions)}")

    return spacing, line_positions.tolist()


def detect_grid_consistent(image: np.ndarray, debug: bool = False) -> dict:
    """
    Detect grid ensuring both directions use same line type (1mm)

    Returns:
        Grid detection result with h_lines, v_lines, and calibration
    """
    # Detect 1mm lines in both directions
    h_spacing, h_lines = detect_grid_lines_1mm(image, 'horizontal', debug)
    v_spacing, v_lines = detect_grid_lines_1mm(image, 'vertical', debug)

    # Validate that spacings are similar (within 30%)
    if h_spacing > 0 and v_spacing > 0:
        ratio = max(h_spacing, v_spacing) / min(h_spacing, v_spacing)
        if ratio > 1.3:
            if debug:
                print(f"⚠ Warning: H/V spacing ratio {ratio:.2f} > 1.3, grid may not be square")

    # Use average spacing (grid should be square)
    if h_spacing > 0 and v_spacing > 0:
        avg_spacing = (h_spacing + v_spacing) / 2
    else:
        avg_spacing = max(h_spacing, v_spacing)

    # Calculate calibration
    # avg_spacing = pixels per 1mm
    pixels_per_mm = avg_spacing
    mv_to_pixel = pixels_per_mm * 10  # 10mm = 1mV

    if debug:
        print(f"\nGrid calibration:")
        print(f"  H spacing: {h_spacing:.2f} px")
        print(f"  V spacing: {v_spacing:.2f} px")
        print(f"  Average: {avg_spacing:.2f} px/mm")
        print(f"  Calibration: {mv_to_pixel:.1f} px/mV")

    return {
        'h_spacing': h_spacing,
        'v_spacing': v_spacing,
        'h_lines': h_lines,
        'v_lines': v_lines,
        'pixels_per_mm': pixels_per_mm,
        'mv_to_pixel': mv_to_pixel,
        'method': 'fft_1mm_consistent'
    }
