#!/usr/bin/env python3
"""
Map ground truth ECG signals (mV vs time) to pixel positions in images.

ECG Layout (4 rows):
  Row 0: I,    aVR,  V1,   V4   (2.5s each, then rhythm preview)
  Row 1: II,   aVL,  V2,   V5   (2.5s each, then rhythm preview)
  Row 2: III,  aVF,  V3,   V6   (2.5s each, then rhythm preview)
  Row 3: II rhythm strip (10 seconds full width)

Standard ECG Parameters:
  - Paper speed: 25 mm/s
  - Voltage scale: 10 mm/mV
  - Image resolution: ~7.8 pixels/mm (for 2200x1700 image)
"""

import numpy as np
import pandas as pd


class SignalToPixelMapper:
    """Maps ECG signal values to pixel positions in standardized images."""

    def __init__(self, image_width=2200, image_height=1700):
        """
        Args:
            image_width: Image width in pixels
            image_height: Image height in pixels
        """
        self.img_w = image_width
        self.img_h = image_height

        # ECG layout configuration
        self.NUM_ROWS = 4
        self.NUM_COLS = 4  # First 3 rows have 4 columns

        # Lead layout (row, column) for first 3 rows
        self.LEAD_LAYOUT = {
            'I':   (0, 0), 'aVR': (0, 1), 'V1': (0, 2), 'V4': (0, 3),
            'II':  (1, 0), 'aVL': (1, 1), 'V2': (1, 2), 'V5': (1, 3),
            'III': (2, 0), 'aVF': (2, 1), 'V3': (2, 2), 'V6': (2, 3),
        }

        # Row 3 is just Lead II rhythm strip (full width)

        # Physical calibration
        self.PIXELS_PER_MM = 7.8  # Approximate for 2200x1700 image
        self.MM_PER_SEC = 25.0    # Paper speed: 25 mm/s
        self.MM_PER_MV = 10.0     # Voltage scale: 10 mm/mV

        # Derived conversions
        self.PIXELS_PER_SEC = self.MM_PER_SEC * self.PIXELS_PER_MM  # ~195 px/s
        self.PIXELS_PER_MV = self.MM_PER_MV * self.PIXELS_PER_MM    # ~78 px/mV

        # Row dimensions (approximate, for 1700 pixel height)
        self.ROW_HEIGHT = self.img_h // self.NUM_ROWS  # ~425 pixels per row

        # Compute baselines (Y-position of 0mV for each row)
        self.BASELINES = [
            self.ROW_HEIGHT * 0.5,   # Row 0 baseline
            self.ROW_HEIGHT * 1.5,   # Row 1 baseline
            self.ROW_HEIGHT * 2.5,   # Row 2 baseline
            self.ROW_HEIGHT * 3.5,   # Row 3 baseline (rhythm strip)
        ]

        # Time duration for each segment (in seconds)
        self.SEGMENT_DURATION = 2.5  # First 3 rows: 2.5s per column
        self.RHYTHM_DURATION = 10.0  # Row 3: 10s full width

    def signal_to_pixels(self, lead_name, signal_mv, sample_rate=1025):
        """
        Convert signal values (mV) to pixel Y-positions.

        Args:
            lead_name: Name of the lead ('I', 'II', etc.)
            signal_mv: Array of signal values in mV (full 10s from CSV, may contain NaNs)
            sample_rate: Sampling rate in Hz (default: 1025 Hz from CSV)

        Returns:
            x_positions: Array of X-pixel positions
            y_positions: Array of Y-pixel positions
        """
        # Determine row and column
        if lead_name in self.LEAD_LAYOUT:
            row, col = self.LEAD_LAYOUT[lead_name]
            is_rhythm_strip = False
        elif lead_name == 'II_rhythm':  # Row 3 rhythm strip
            row = 3
            col = 0
            is_rhythm_strip = True
        else:
            raise ValueError(f"Unknown lead: {lead_name}")

        if is_rhythm_strip:
            # Row 3: Full width, 10 seconds
            # Extract only non-NaN values
            valid_mask = ~np.isnan(signal_mv)
            signal_mv = signal_mv[valid_mask]

            duration = self.RHYTHM_DURATION
            x_start = 0
            x_end = self.img_w

            # Time array for valid samples
            time_array = np.arange(len(signal_mv)) / sample_rate
        else:
            # Rows 0-2: Extract the 2.5s segment for this lead based on column
            #
            # CSV structure: Different leads recorded in different time segments
            # Column 0 leads (I, II, III):     samples 0-2562     (CSV seconds 0.0-2.5)
            # Column 1 leads (aVR, aVL, aVF):  samples 2563-5125  (CSV seconds 2.5-5.0)
            # Column 2 leads (V1, V2, V3):     samples 5126-7688  (CSV seconds 5.0-7.5)
            # Column 3 leads (V4, V5, V6):     samples 7689-10251 (CSV seconds 7.5-10.0)
            #
            # CRITICAL: Extract based on column FIRST, then filter NaNs
            # (old code removed NaNs first, causing time misalignment)

            samples_per_segment = int(self.SEGMENT_DURATION * sample_rate) + 1  # 2563
            segment_start = col * samples_per_segment
            segment_end = segment_start + samples_per_segment

            # Extract the specific time segment (KEEP NaNs for now)
            if segment_end <= len(signal_mv):
                signal_segment = signal_mv[segment_start:segment_end]
            else:
                # Handle edge case where CSV is shorter than expected
                signal_segment = signal_mv[segment_start:]
                # Pad with NaNs if needed
                if len(signal_segment) < samples_per_segment:
                    pad_length = samples_per_segment - len(signal_segment)
                    signal_segment = np.pad(signal_segment, (0, pad_length),
                                          constant_values=np.nan)

            duration = self.SEGMENT_DURATION
            col_width = self.img_w / self.NUM_COLS
            x_start = col * col_width
            x_end = (col + 1) * col_width

            # Time array for this segment (0-2.5s within this column)
            time_array = np.arange(len(signal_segment)) / sample_rate

        # Filter to exact duration (safety check)
        mask = time_array < duration
        time_array = time_array[mask]
        signal_mv = signal_segment[mask] if not is_rhythm_strip else signal_mv[mask]

        # Convert time to X-position
        x_positions = x_start + (time_array / duration) * (x_end - x_start)

        # Convert mV to Y-position (baseline - signal*pixels_per_mv)
        # Negative because Y increases downward
        baseline_y = self.BASELINES[row]
        y_positions = baseline_y - (signal_mv * self.PIXELS_PER_MV)

        return x_positions.astype(np.int32), y_positions.astype(np.float32)

    def pixel_to_signal(self, lead_name, x_pixel, y_pixel):
        """
        Convert pixel position to signal value (mV).

        Args:
            lead_name: Name of the lead
            x_pixel: X-pixel position
            y_pixel: Y-pixel position

        Returns:
            time (seconds), signal_value (mV)
        """
        # Determine row
        if lead_name in self.LEAD_LAYOUT:
            row, col = self.LEAD_LAYOUT[lead_name]
            is_rhythm_strip = False
        elif lead_name == 'II_rhythm':
            row = 3
            col = 0
            is_rhythm_strip = True
        else:
            raise ValueError(f"Unknown lead: {lead_name}")

        # Convert X-pixel to time
        if is_rhythm_strip:
            time = (x_pixel / self.img_w) * self.RHYTHM_DURATION
        else:
            col_width = self.img_w / self.NUM_COLS
            x_in_col = x_pixel - col * col_width
            time = (x_in_col / col_width) * self.SEGMENT_DURATION

        # Convert Y-pixel to mV
        baseline_y = self.BASELINES[row]
        signal_mv = (baseline_y - y_pixel) / self.PIXELS_PER_MV

        return time, signal_mv


def load_ground_truth_signal(csv_path):
    """Load ground truth signal from CSV file."""
    df = pd.read_csv(csv_path)

    # CSV columns should be: I, II, III, aVR, aVL, aVF, V1-V6
    # Each row is a time sample at 1025 Hz
    return df


def main():
    """Test signal to pixel mapping."""
    mapper = SignalToPixelMapper(image_width=2200, image_height=1700)

    # Create synthetic signal (1 second, 1025 samples)
    sample_rate = 1025
    duration = 1.0
    num_samples = int(sample_rate * duration)

    # Synthetic sine wave (0.5 mV amplitude, 1 Hz)
    time = np.linspace(0, duration, num_samples)
    signal_mv = 0.5 * np.sin(2 * np.pi * 1.0 * time)

    # Test mapping for Lead I
    x_pos, y_pos = mapper.signal_to_pixels('I', signal_mv, sample_rate)

    print("Signal to Pixel Mapping Test:")
    print(f"  Input: {num_samples} samples at {sample_rate} Hz")
    print(f"  Output: {len(x_pos)} pixel positions")
    print(f"  X range: {x_pos.min():.0f} - {x_pos.max():.0f} pixels")
    print(f"  Y range: {y_pos.min():.1f} - {y_pos.max():.1f} pixels")
    print(f"  Y baseline: {mapper.BASELINES[0]:.1f} pixels")
    print(f"\nCalibration:")
    print(f"  Pixels per mV: {mapper.PIXELS_PER_MV:.1f}")
    print(f"  Pixels per second: {mapper.PIXELS_PER_SEC:.1f}")


if __name__ == '__main__':
    main()
