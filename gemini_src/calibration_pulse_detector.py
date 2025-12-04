"""
Detect and skip calibration pulse at the start of ECG leads
"""

import numpy as np
import cv2
from scipy import signal


def detect_calibration_pulse(lead_image: np.ndarray, baseline_y: float) -> int:
    """
    Detect calibration pulse (rectangular wave) at start of lead

    The calibration pulse is a 1mV square wave that appears at the beginning
    of most ECG leads. It's typically 200ms (5mm at 25mm/s) wide.

    Args:
        lead_image: Lead region image
        baseline_y: Baseline Y-coordinate

    Returns:
        X-coordinate where calibration pulse ends (start of actual ECG signal)
        Returns 0 if no pulse detected
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Extract trace position for each column (same as baseline detection)
    # Use color if available to isolate black trace
    is_color = len(lead_image.shape) == 3

    trace_y = np.zeros(width)
    for col in range(width):
        if is_color:
            # Color: find black pixels (ECG trace only)
            column_bgr = lead_image[:, col, :]
            b = column_bgr[:, 0]
            g = column_bgr[:, 1]
            r = column_bgr[:, 2]
            black_mask = (r < 80) & (g < 80) & (b < 80)
        else:
            # Grayscale: threshold
            column = gray[:, col]
            black_mask = column < 120

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]
            trace_y[col] = np.median(black_positions)
        else:
            trace_y[col] = baseline_y

    # Calibration pulse characteristics:
    # 1. Starts at beginning of lead (first ~50 pixels)
    # 2. Has sharp vertical edges (high variance in Y position)
    # 3. Has flat top and bottom (rectangular shape)
    # 4. Returns to baseline after pulse

    # Look at first 150 pixels (should cover typical pulse width)
    search_width = min(150, width // 3)
    trace_start = trace_y[:search_width]

    # Calculate absolute deviation from baseline
    deviation = np.abs(trace_start - baseline_y)

    # Calibration pulse has deviation > threshold (typically 1mV = ~8mm)
    # At 8 px/mm, 1mV calibration = ~80 pixels vertical
    # But we're looking at trace position, so ~8mm = ~40 pixels deviation
    pulse_threshold = 20  # pixels

    # Find regions with high deviation (pulse active)
    pulse_active = deviation > pulse_threshold

    if not np.any(pulse_active):
        # No calibration pulse detected
        return 0

    # Find where pulse ends (last high deviation pixel)
    pulse_indices = np.where(pulse_active)[0]

    # Check if pulse starts near beginning
    if pulse_indices[0] > 30:
        # Pulse doesn't start at beginning, probably not a calibration pulse
        return 0

    # Pulse ends where deviation returns to near-baseline
    pulse_end = pulse_indices[-1]

    # Add safety margin (pulse might have gradual return)
    # Look for stable baseline after pulse
    if pulse_end < width - 20:
        # Check next 20 pixels for stability
        post_pulse = trace_y[pulse_end+1:pulse_end+21]
        post_deviation = np.abs(post_pulse - baseline_y)

        # If still variable, extend pulse end
        while np.mean(post_deviation) > pulse_threshold/2 and pulse_end < width - 20:
            pulse_end += 5
            post_pulse = trace_y[pulse_end+1:min(pulse_end+21, width)]
            post_deviation = np.abs(post_pulse - baseline_y)

    # Add small safety margin
    pulse_end += 5

    return min(pulse_end, width - 1)


def detect_calibration_pulse_robust(lead_image: np.ndarray, baseline_y: float,
                                     debug: bool = False) -> int:
    """
    Robust calibration pulse detection with multiple strategies

    Returns:
        X-coordinate where actual ECG starts (after calibration pulse)
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Method 1: Detect vertical edges (sharp rise/fall of calibration pulse)
    edges = cv2.Canny(gray, 50, 150)

    # Sum edges vertically to find columns with strong vertical edges
    edge_sum = np.sum(edges, axis=0)

    # Look for two strong edges near the start (pulse up and down)
    search_width = min(150, width // 3)
    edge_peaks = signal.find_peaks(edge_sum[:search_width],
                                   height=np.max(edge_sum[:search_width]) * 0.3,
                                   distance=10)[0]

    if len(edge_peaks) >= 2:
        # Calibration pulse has 2+ edges (up, flat, down)
        # Signal starts after the last edge in the pulse group
        pulse_end = edge_peaks[-1]

        # Add margin
        pulse_end += 10

        if debug:
            print(f"Calibration pulse detected via edges: ends at x={pulse_end}")

        return min(pulse_end, width - 1)

    # Method 2: Fallback to deviation-based detection
    pulse_end = detect_calibration_pulse(lead_image, baseline_y)

    if debug:
        if pulse_end > 0:
            print(f"Calibration pulse detected via deviation: ends at x={pulse_end}")
        else:
            print("No calibration pulse detected")

    return pulse_end


def extract_baseline_from_pulse(lead_image: np.ndarray) -> float:
    """
    Extract baseline (0mV) from calibration pulse

    The calibration pulse shows:
    - Flat region at baseline (0mV) where ECG waveform continues AFTER the pulse
    - Pulse peak at +1mV (or -1mV if inverted)

    Returns:
        Y-coordinate of baseline, or -1 if no pulse detected
    """
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    height, width = gray.shape

    # Look at first 200 pixels for calibration pulse and region after it
    search_width = min(200, width // 2)

    # Use color if available to isolate black trace
    is_color = len(lead_image.shape) == 3
    trace_y_values = []

    for col in range(search_width):
        if is_color:
            # Color: find black pixels (ECG trace only)
            column_bgr = lead_image[:, col, :]
            b = column_bgr[:, 0]
            g = column_bgr[:, 1]
            r = column_bgr[:, 2]
            black_mask = (r < 80) & (g < 80) & (b < 80)
        else:
            # Grayscale: threshold
            column = gray[:, col]
            black_mask = column < 120

        if np.any(black_mask):
            black_positions = np.where(black_mask)[0]
            trace_y_values.append(np.median(black_positions))

    if len(trace_y_values) < 20:
        # Not enough points detected
        return -1

    trace_y = np.array(trace_y_values)

    # Check if there's a pulse (significant variation in Y)
    y_range = trace_y.max() - trace_y.min()

    if y_range < 40:  # Pulse should be ~60-90 pixels for 1mV
        # No clear pulse detected
        return -1

    # The baseline is where the waveform sits AFTER the calibration pulse
    # Look at the second half of the search region (after the pulse)
    after_pulse_start = search_width // 2
    if after_pulse_start < len(trace_y):
        after_pulse_region = trace_y[after_pulse_start:]

        # Baseline is the median Y in the stable region after the pulse
        # Use median to avoid outliers from ECG waveform features
        baseline_y = float(np.median(after_pulse_region))
    else:
        # Fallback: use the most common Y value in the entire region
        # The baseline should be where the trace spends most time
        hist, bins = np.histogram(trace_y, bins=50)
        baseline_y = float(bins[np.argmax(hist)])

    return baseline_y


def crop_lead_after_pulse(lead_image: np.ndarray, baseline_y: float,
                          debug: bool = False) -> tuple:
    """
    Crop lead image to start after calibration pulse and remove left edge artifacts

    Returns:
        (cropped_image, start_x_offset)
    """
    pulse_end = detect_calibration_pulse_robust(lead_image, baseline_y, debug)

    # Always crop at least the first 10 pixels to remove left border/label artifacts
    # Even if no calibration pulse is detected
    start_x = max(pulse_end, 10)

    # Additional safety: skip any vertical lines at the start
    # Check first 30 pixels for vertical edges (borders, separators)
    if len(lead_image.shape) == 3:
        gray = cv2.cvtColor(lead_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = lead_image

    search_width = min(30, lead_image.shape[1] // 4)

    # Look for columns with many dark pixels (vertical lines)
    for col in range(start_x, start_x + search_width):
        if col >= gray.shape[1]:
            break

        column = gray[:, col]
        dark_count = np.sum(column < 120)

        # If >80% of column is dark, it's likely a vertical line/border
        if dark_count > 0.8 * len(column):
            start_x = col + 1
        else:
            # Found first column that's not a vertical line
            break

    if start_x > 0 and start_x < lead_image.shape[1]:
        cropped = lead_image[:, start_x:]
        return cropped, start_x
    else:
        # Safety fallback
        return lead_image, 0
