"""
Smart grid frequency detection that chooses peak closest to expected value
Fixes variant -0012 failures where FFT picks wrong frequency
"""

import numpy as np
import cv2
from scipy import signal
from typing import Tuple, List


def detect_grid_spacing_fft_smart(image: np.ndarray, direction: str = 'horizontal',
                                   debug: bool = False) -> Tuple[float, List[int]]:
    """
    Smart FFT detection that chooses peak closest to expected mv_to_pixel value
    instead of just the strongest peak
    """
    EXPECTED_MV = 78.0  # Empirical calibration from 50 clean images
    TOLERANCE = 0.4  # 40% tolerance

    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Create projection
    if direction == 'horizontal':
        projection = np.mean(gray, axis=1)
    else:
        projection = np.mean(gray, axis=0)

    # Remove DC component
    projection = projection - np.mean(projection)

    # Apply window function
    window = signal.windows.hann(len(projection))
    projection_windowed = projection * window

    # Compute FFT
    fft = np.fft.rfft(projection_windowed)
    freqs = np.fft.rfftfreq(len(projection_windowed))
    magnitude = np.abs(fft)

    # Find ALL significant peaks (not just strongest)
    peak_indices = signal.find_peaks(magnitude[1:],
                                     height=np.max(magnitude) * 0.05,  # Lower threshold to find more peaks
                                     distance=2)[0] + 1

    if len(peak_indices) == 0:
        return 0, []

    # Evaluate each peak and choose the one closest to expected mv_to_pixel
    best_peak_idx = None
    best_error = float('inf')

    for peak_idx in peak_indices:
        freq = freqs[peak_idx]
        if freq == 0:
            continue

        spacing = 1.0 / freq

        # Calculate what mv_to_pixel this would give
        # Heuristic: spacing > 15 → large boxes (5mm), else small boxes (1mm)
        if spacing > 15:
            pixels_per_mm = spacing / 5.0
        else:
            pixels_per_mm = spacing

        mv_to_pixel = pixels_per_mm * 10

        # How far is this from expected value?
        error = abs(mv_to_pixel - EXPECTED_MV)
        error_pct = error / EXPECTED_MV

        # If within tolerance and better than previous best, use it
        if error_pct < TOLERANCE and error < best_error:
            best_error = error
            best_peak_idx = peak_idx

    # If no peak in acceptable range, fall back to strongest peak
    if best_peak_idx is None:
        best_peak_idx = peak_indices[np.argmax(magnitude[peak_indices])]

    dominant_freq = freqs[best_peak_idx]
    spacing = 1.0 / dominant_freq if dominant_freq > 0 else 0

    # Refine with autocorrelation
    autocorr = signal.correlate(projection, projection, mode='same')
    autocorr = autocorr[len(autocorr)//2:]

    autocorr_peaks = signal.find_peaks(autocorr,
                                       height=np.max(autocorr) * 0.3,
                                       distance=int(spacing * 0.8) if spacing > 0 else 10)[0]

    if len(autocorr_peaks) > 1:
        spacing_refined = np.median(np.diff(autocorr_peaks))
        spacing = spacing_refined

    # Detect line positions
    if spacing > 0:
        nyquist = 0.5
        low_freq = max(0.001, dominant_freq - 0.05)
        high_freq = min(nyquist - 0.001, dominant_freq + 0.05)

        try:
            sos = signal.butter(4, [low_freq, high_freq], btype='band', output='sos', fs=1.0)
            filtered = signal.sosfilt(sos, projection)

            line_positions = signal.find_peaks(-filtered,
                                              distance=int(spacing * 0.7),
                                              prominence=np.std(filtered) * 0.5)[0]
        except:
            line_positions = np.array([])
    else:
        line_positions = np.array([])

    if debug:
        print(f"{direction.capitalize()} grid (SMART):")
        print(f"  Dominant frequency: {dominant_freq:.6f}")
        print(f"  Spacing: {spacing:.2f} pixels")
        print(f"  Lines detected: {len(line_positions)}")
        print(f"  Found {len(peak_indices)} peaks, chose best match to expected value")

    return spacing, line_positions.tolist()


def detect_grid_robust_smart(image: np.ndarray, debug: bool = False) -> dict:
    """
    Smart grid detection that chooses peaks closest to expected calibration
    """
    h_spacing, h_lines = detect_grid_spacing_fft_smart(image, 'horizontal', debug)
    v_spacing, v_lines = detect_grid_spacing_fft_smart(image, 'vertical', debug)

    avg_spacing = (h_spacing + v_spacing) / 2 if h_spacing > 0 and v_spacing > 0 else max(h_spacing, v_spacing)

    # Determine box type
    if avg_spacing > 15:
        pixels_per_mm = avg_spacing / 5.0
        box_type = "large (5mm)"
    else:
        pixels_per_mm = avg_spacing
        box_type = "small (1mm)"

    mv_to_pixel = pixels_per_mm * 10

    result = {
        'h_spacing': h_spacing,
        'v_spacing': v_spacing,
        'h_lines': h_lines,
        'v_lines': v_lines,
        'pixels_per_mm': pixels_per_mm,
        'mv_to_pixel': mv_to_pixel,
        'method': 'fft_smart'
    }

    if debug:
        print("\n" + "="*60)
        print("SMART FREQUENCY-BASED GRID DETECTION")
        print("="*60)
        print(f"Horizontal spacing: {h_spacing:.2f} pixels")
        print(f"Vertical spacing: {v_spacing:.2f} pixels")
        print(f"Detected box type: {box_type}")
        print(f"Calibration (mv_to_pixel): {mv_to_pixel:.2f}")
        print(f"Expected: 78.3, Error: {abs(mv_to_pixel - 78.3)/78.3*100:.1f}%")

    return result
