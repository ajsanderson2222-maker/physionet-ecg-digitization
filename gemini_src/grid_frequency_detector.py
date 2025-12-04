"""
Frequency-domain grid detection using FFT and autocorrelation
Works even with warped/curved grid lines by detecting periodicity
"""

import numpy as np
import cv2
from scipy import signal, ndimage
from typing import Tuple, List
import matplotlib.pyplot as plt


def detect_grid_spacing_fft(image: np.ndarray, direction: str = 'horizontal',
                            debug: bool = False) -> Tuple[float, List[int]]:
    """
    Detect grid spacing using FFT to find dominant frequency
    Works even with warped/curved lines by analyzing periodicity

    Args:
        image: Input image (grayscale or color)
        direction: 'horizontal' or 'vertical'
        debug: If True, plot debug visualizations

    Returns:
        (spacing_in_pixels, line_positions)
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Create projection (sum along appropriate axis)
    if direction == 'horizontal':
        # For horizontal lines, project vertically (sum along x-axis)
        projection = np.mean(gray, axis=1)
        axis_length = gray.shape[0]
    else:
        # For vertical lines, project horizontally (sum along y-axis)
        projection = np.mean(gray, axis=0)
        axis_length = gray.shape[1]

    # Remove DC component (mean) to focus on variations
    projection = projection - np.mean(projection)

    # Apply window function to reduce edge effects
    window = signal.windows.hann(len(projection))
    projection_windowed = projection * window

    # Compute FFT
    fft = np.fft.rfft(projection_windowed)
    freqs = np.fft.rfftfreq(len(projection_windowed))
    magnitude = np.abs(fft)

    # Find peaks in frequency domain (ignore DC component at freq=0)
    # Grid spacing creates strong peak at specific frequency
    peak_indices = signal.find_peaks(magnitude[1:],
                                     height=np.max(magnitude) * 0.1,
                                     distance=3)[0] + 1  # +1 because we skipped DC

    if len(peak_indices) == 0:
        return 0, []

    # The strongest peak corresponds to the dominant grid spacing
    strongest_peak_idx = peak_indices[np.argmax(magnitude[peak_indices])]
    dominant_freq = freqs[strongest_peak_idx]
    spacing = 1.0 / dominant_freq if dominant_freq > 0 else 0

    # Now use autocorrelation to refine and find actual line positions
    autocorr = signal.correlate(projection, projection, mode='same')
    autocorr = autocorr[len(autocorr)//2:]  # Keep only positive lags

    # Find peaks in autocorrelation (these correspond to grid spacing)
    autocorr_peaks = signal.find_peaks(autocorr,
                                       height=np.max(autocorr) * 0.3,
                                       distance=int(spacing * 0.8))[0]

    if len(autocorr_peaks) > 1:
        # Refine spacing estimate from autocorrelation peaks
        spacing_refined = np.median(np.diff(autocorr_peaks))
        spacing = spacing_refined

    # Detect actual line positions using peak finding on projection
    # First enhance the signal by bandpass filtering around the detected frequency
    if spacing > 0:
        # Create bandpass filter centered at grid frequency
        nyquist = 0.5
        low_freq = max(0.001, dominant_freq - 0.05)
        high_freq = min(nyquist - 0.001, dominant_freq + 0.05)

        sos = signal.butter(4, [low_freq, high_freq], btype='band', output='sos', fs=1.0)
        filtered = signal.sosfilt(sos, projection)

        # Find zero crossings or peaks in filtered signal
        # Use negative of projection because grid lines are often dark
        line_positions = signal.find_peaks(-filtered,
                                          distance=int(spacing * 0.7),
                                          prominence=np.std(filtered) * 0.5)[0]
    else:
        line_positions = []

    if debug:
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))

        # Original projection
        axes[0].plot(projection)
        axes[0].set_title(f'{direction.capitalize()} Projection')
        axes[0].set_xlabel('Position (pixels)')

        # FFT magnitude
        axes[1].plot(freqs[1:100], magnitude[1:100])
        axes[1].axvline(dominant_freq, color='r', linestyle='--',
                       label=f'Dominant freq: {dominant_freq:.4f}')
        axes[1].set_title('FFT Magnitude')
        axes[1].set_xlabel('Frequency')
        axes[1].legend()

        # Autocorrelation
        axes[2].plot(autocorr)
        if len(autocorr_peaks) > 0:
            axes[2].plot(autocorr_peaks, autocorr[autocorr_peaks], 'ro')
        axes[2].set_title(f'Autocorrelation (spacing ≈ {spacing:.1f} pixels)')
        axes[2].set_xlabel('Lag (pixels)')

        # Detected lines on projection
        axes[3].plot(projection)
        if len(line_positions) > 0:
            axes[3].plot(line_positions, projection[line_positions], 'ro',
                        label=f'{len(line_positions)} lines detected')
        axes[3].set_title('Detected Line Positions')
        axes[3].set_xlabel('Position (pixels)')
        axes[3].legend()

        plt.tight_layout()
        plt.savefig(f'/home/ajsan/ECG/outputs/grid_fft_debug_{direction}.png', dpi=150)
        plt.close()

        print(f"{direction.capitalize()} grid:")
        print(f"  Dominant frequency: {dominant_freq:.6f}")
        print(f"  Spacing: {spacing:.2f} pixels")
        print(f"  Lines detected: {len(line_positions)}")

    return spacing, line_positions.tolist()


def detect_grid_robust(image: np.ndarray, debug: bool = False) -> dict:
    """
    Robustly detect ECG grid using frequency analysis

    Returns:
        Dictionary with:
        - h_spacing: Horizontal grid spacing (pixels)
        - v_spacing: Vertical grid spacing (pixels)
        - h_lines: Y-coordinates of horizontal lines
        - v_lines: X-coordinates of vertical lines
        - pixels_per_mm: Calibration (assuming 1mm grid boxes)
    """
    h_spacing, h_lines = detect_grid_spacing_fft(image, 'horizontal', debug)
    v_spacing, v_lines = detect_grid_spacing_fft(image, 'vertical', debug)

    # FFT typically detects the LARGE boxes (5mm), not small boxes (1mm)
    # because large boxes have bolder/darker lines with stronger frequency response
    avg_spacing = (h_spacing + v_spacing) / 2 if h_spacing > 0 and v_spacing > 0 else max(h_spacing, v_spacing)

    # Determine if we detected small boxes (1mm) or large boxes (5mm)
    # Heuristic: If spacing > 15 pixels, it's likely a large box (5mm)
    #            If spacing < 15 pixels, it's likely a small box (1mm)
    if avg_spacing > 15:
        # Detected large boxes (5mm)
        pixels_per_mm = avg_spacing / 5.0
        box_type = "large (5mm)"
    else:
        # Detected small boxes (1mm)
        pixels_per_mm = avg_spacing
        box_type = "small (1mm)"

    # Calculate mv_to_pixel (following winning solution)
    # Standard ECG: 10mm = 1mV
    mv_to_pixel = pixels_per_mm * 10

    result = {
        'h_spacing': h_spacing,
        'v_spacing': v_spacing,
        'h_lines': h_lines,
        'v_lines': v_lines,
        'pixels_per_mm': pixels_per_mm,
        'mv_to_pixel': mv_to_pixel,
    }

    if debug:
        print("\n" + "="*60)
        print("FREQUENCY-BASED GRID DETECTION RESULTS")
        print("="*60)
        print(f"Horizontal spacing: {h_spacing:.2f} pixels")
        print(f"Vertical spacing: {v_spacing:.2f} pixels")
        print(f"Detected box type: {box_type}")
        print(f"Pixels per mm: {pixels_per_mm:.2f}")
        print(f"Calibration (mv_to_pixel): {mv_to_pixel:.2f}")
        print(f"Expected from winning solution: 78.3")
        print(f"Error: {abs(mv_to_pixel - 78.3):.2f} ({abs(mv_to_pixel - 78.3)/78.3*100:.1f}%)")
        print(f"Horizontal lines: {len(h_lines)}")
        print(f"Vertical lines: {len(v_lines)}")

    return result
