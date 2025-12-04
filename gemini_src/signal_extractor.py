"""
Signal trace extraction from lead regions
Extracts time series waveforms from ECG lead images
"""

import numpy as np
import cv2
from scipy import signal, interpolate
from typing import Tuple, Optional
from calibration_pulse_detector import crop_lead_after_pulse, extract_baseline_from_pulse
import matplotlib.pyplot as plt # Added for debugging

def find_baseline(lead_image: np.ndarray) -> float:
    """
    Find the baseline (0mV reference) in a lead image using flat regions method

    The baseline is where the ECG waveform is relatively flat between heartbeats
    (the isoelectric segments)

    Args:
        lead_image: Lead region image

    Returns:
        Y-coordinate of baseline (relative to lead image)
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Step 1: Extract the trace position for each column
    # Use color if available to isolate black trace from red grid
    is_color = len(lead_image.shape) == 3

    trace_y = np.zeros(width)
    for col in range(width):
        if is_color:
            # Color: find ECG trace
            column_bgr = lead_image[:, col, :]
            b = column_bgr[:, 0]
            g = column_bgr[:, 1]
            r = column_bgr[:, 2]

            # Strict threshold for clean digital images
            black_mask = (r < 40) & (g < 40) & (b < 40)
        else:
            # Grayscale: threshold
            column = gray[:, col]
            black_mask = column < 120

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]
            # Use median for all cases (simplest and works best with strict threshold)
            # With threshold < 40, we only get the darkest core pixels anyway
            signal_y = np.median(black_positions)
            # Store as offset from baseline
            # In image coordinates: smaller Y = higher on screen = positive voltage
            # So we need: baseline_y - signal_y (upward = positive)
            trace_y[col] = baseline_y - signal_y
        else:
            # No signal found - interpolate from neighbors
            trace_y[col] = np.nan

    # Fill NaN values with interpolation
    valid_idx = ~np.isnan(trace_y)
    if np.sum(valid_idx) < 2:
        return height / 2.0

    trace_y[~valid_idx] = np.interp(
        np.where(~valid_idx)[0],
        np.where(valid_idx)[0],
        trace_y[valid_idx]
    )

    # Step 2: Find flat regions (low local variance)
    # These are isoelectric segments where ECG returns to baseline
    window_size = max(5, width // 20)
    trace_variance = np.array([
        np.var(trace_y[max(0, i-window_size):min(width, i+window_size)])
        for i in range(width)
    ])

    # Flat regions have low variance
    flat_threshold = np.percentile(trace_variance, 25)  # Bottom 25% variance
    flat_regions = trace_variance < flat_threshold

    if np.sum(flat_regions) < 10:
        # Not enough flat regions, fall back to median
        return float(np.median(trace_y))

    # Step 3: Baseline is the median Y position in flat regions
    baseline_y = np.median(trace_y[flat_regions])

    return float(baseline_y)


def extract_signal_column_min(lead_image: np.ndarray, baseline_y: float, debug: bool = False, record_id: str = "debug", lead_name: str = "I") -> np.ndarray:
    print(f"DEBUG: extract_signal_column_min received debug={debug}") # Added debug print
    """
    Extract signal using color-aware trace following

    For color images with red grid, we can isolate black ECG trace perfectly.
    For grayscale, fall back to threshold method.

    Args:
        lead_image: Lead region image (BGR color or grayscale)
        baseline_y: Baseline Y-coordinate
        debug: Enable debug visualizations
        record_id: For naming debug files
        lead_name: For naming debug files

    Returns:
        Signal array (amplitude in pixels, relative to baseline)
    """
    height, width = lead_image.shape[:2]
    signal_trace = np.zeros(width)

    is_color = len(lead_image.shape) == 3

    debug_columns = [width // 4, width // 2, width * 3 // 4] if width > 4 else []
    debug_masks = {}
    debug_positions = {}

    for col in range(width):
        if is_color:
            column_bgr = lead_image[:, col, :]
            b = column_bgr[:, 0]
            g = column_bgr[:, 1]
            r = column_bgr[:, 2]
            black_mask = (r < 40) & (g < 40) & (b < 40)
        else:
            column = lead_image[:, col]
            black_mask = column < 120

        if debug and col in debug_columns:
            debug_masks[col] = black_mask
            debug_positions[col] = np.where(black_mask)[0]

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]

            # Filter out text labels (re-enabled to restore 13.25 dB SNR)
            if len(black_positions) > 20:
                signal_trace[col] = np.nan
                continue

            signal_y = np.median(black_positions) # Re-enabled median
            signal_trace[col] = baseline_y - signal_y
        else:
            signal_trace[col] = np.nan

    # Fill NaN values (columns with no trace detected) via interpolation
    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )
    else:
        signal_trace[np.isnan(signal_trace)] = 0.0

    if debug:
        print(f"DEBUG: Processing debug columns: {debug_columns}")
        for col in debug_columns:
            if col in debug_masks and col in debug_positions:
                print(f"DEBUG: Plotting debug info for column {col}. Black mask shape: {debug_masks[col].shape}, Black positions count: {len(debug_positions[col])}")
                fig, ax = plt.subplots(1, 2, figsize=(10, 5))
                
                # Visualize black_mask
                ax[0].imshow(lead_image[:, col, 0][:, np.newaxis] if is_color else lead_image[:, col][:, np.newaxis], cmap='gray')
                ax[0].imshow(debug_masks[col][:, np.newaxis], cmap='binary', alpha=0.5, extent=[0, 1, height, 0])
                ax[0].set_title(f"Column {col} Black Mask")
                ax[0].set_xlabel("Mask (alpha)")
                ax[0].set_ylabel("Y-pixel")

                # Plot black_positions
                ax[1].plot(debug_positions[col], np.zeros_like(debug_positions[col]), 'ro', markersize=4)
                ax[1].set_ylim(height, 0) # Invert Y-axis to match image convention
                ax[1].set_title(f"Column {col} Black Positions")
                ax[1].set_xlabel("Black Pixel Y-Position")
                ax[1].set_yticks([]) # Remove y-ticks
                plt.tight_layout()
                plt.savefig(f'../outputs/debug_{record_id}_{lead_name}_col_{col}_mask_pos.png')
                plt.close()
            else:
                print(f"DEBUG: No debug info for column {col} (mask or positions missing).")


    return signal_trace


def smooth_and_clean_signal(signal_trace: np.ndarray,
                            window_size: int = 3) -> np.ndarray:
    """
    Clean and smooth extracted signal

    Args:
        signal_trace: Raw signal trace
        window_size: Smoothing window size

    Returns:
        Cleaned signal
    """
    # Median filter removed - was blurring sharp features
    # Keep the signal as-is or apply only light Savitzky-Golay smoothing
    cleaned = signal_trace

    # Light smoothing with Savitzky-Golay filter (optional)
    if window_size >= 3 and len(cleaned) > window_size:
        window_size = min(window_size, len(cleaned))
        if window_size % 2 == 0:
            window_size -= 1
        if window_size >= 3:
            cleaned = signal.savgol_filter(cleaned, window_size, polyorder=2)

    return cleaned


def pixels_to_millivolts(signal_pixels: np.ndarray, mv_per_pixel: float) -> np.ndarray:
    """
    Convert pixel amplitudes to millivolts

    Args:
        signal_pixels: Signal in pixels (relative to baseline)
        mv_per_pixel: Calibration factor (mV per pixel)

    Returns:
        Signal in millivolts
    """
    return signal_pixels * mv_per_pixel


def resample_signal(signal: np.ndarray, target_length: int) -> np.ndarray:
    """
    Resample signal to target length using interpolation

    Args:
        signal: Input signal
        target_length: Desired output length

    Returns:
        Resampled signal
    """
    if len(signal) == target_length:
        return signal

    # Create interpolation function
    x_old = np.linspace(0, 1, len(signal))
    x_new = np.linspace(0, 1, target_length)

    # Use cubic interpolation
    interp_func = interpolate.interp1d(x_old, signal, kind='cubic',
                                       bounds_error=False, fill_value='extrapolate')

    return interp_func(x_new)


def extract_lead_signal(lead_data: dict,
                       grid_result: dict,
                       target_samples: Optional[int] = None,
                       skip_calibration: bool = True) -> np.ndarray:
    """
    Extract complete signal from a lead

    Args:
        lead_data: Lead dictionary with 'image' key
        grid_result: Grid calibration data with 'mv_to_pixel'
        target_samples: Target number of samples (for resampling)
        skip_calibration: Skip calibration pulse at start of lead

    Returns:
        Signal array in millivolts
    """
    lead_image = lead_data['image']

    # Try to extract baseline from calibration pulse (more accurate)
    baseline_from_pulse = extract_baseline_from_pulse(lead_image)

    if baseline_from_pulse > 0:
        # Successfully extracted baseline from calibration pulse
        # This is the ground truth reference - trust it!
        baseline_y = baseline_from_pulse
        got_baseline_from_pulse = True
    else:
        # Fall back to flat regions method
        baseline_y = find_baseline(lead_image)
        got_baseline_from_pulse = False

    # Skip calibration pulse if requested
    if skip_calibration:
        lead_image_cropped, pulse_offset = crop_lead_after_pulse(lead_image, baseline_y, debug=False)

        if pulse_offset > 0:
            # If we got baseline from calibration pulse, keep it
            # (The baseline Y-coordinate doesn't change when we crop horizontally)
            if not got_baseline_from_pulse:
                # Only recalculate if we didn't have pulse baseline
                baseline_y = find_baseline(lead_image_cropped)

            lead_image = lead_image_cropped

    # Extract signal trace (in pixels)
    signal_pixels = extract_signal_column_min(lead_image, baseline_y)

    # Clean and smooth
    signal_pixels = smooth_and_clean_signal(signal_pixels)

    # Convert to millivolts
    # Grid calibration gives vertical scaling (mv_to_pixel)
    # Standard ECG: 10mm = 1mV vertically
    # Since grid is square, we use same px/mm for amplitude

    # Calculate px/mm from vertical calibration
    mv_to_pixel = grid_result.get('mv_to_pixel', 47.0)
    pixels_per_10mm = mv_to_pixel  # 10mm vertically = 1mV
    pixels_per_mm = pixels_per_10mm / 10.0

    # For amplitude: 10mm = 1mV, so 1mm = 0.1mV
    # signal_pixels is in pixel units, relative to baseline
    # Convert: pixels → mm → mV
    mm_per_pixel = 1.0 / pixels_per_mm
    signal_mm = signal_pixels * mm_per_pixel
    signal_mv = signal_mm * 0.1  # 1mm = 0.1mV vertically

    # Resample if target length specified
    if target_samples is not None:
        signal_mv = resample_signal(signal_mv, target_samples)

    return signal_mv