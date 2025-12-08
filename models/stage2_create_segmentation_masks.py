#!/usr/bin/env python3
"""
Create segmentation masks from ground truth ECG signals.

For each training image:
1. Load ground truth signal CSV
2. Convert signal values to pixel Y-positions using SignalToPixelMapper
3. Create binary segmentation mask (trace pixels = 1, background = 0)
4. Save masks for training
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from signal_to_pixel_mapper import SignalToPixelMapper
import pickle


def create_trace_mask(image_shape, x_positions, y_positions, line_width=3):
    """
    Create binary segmentation mask from trace positions.

    Args:
        image_shape: (height, width) of image
        x_positions: Array of X-pixel positions
        y_positions: Array of Y-pixel positions (corresponding to x_positions)
        line_width: Width of trace line in pixels

    Returns:
        mask: Binary mask [H, W] with trace pixels = 1
    """
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.uint8)

    # Draw trace line
    for i in range(len(x_positions) - 1):
        x1, y1 = int(x_positions[i]), int(y_positions[i])
        x2, y2 = int(x_positions[i + 1]), int(y_positions[i + 1])

        # Clip to image bounds
        x1 = np.clip(x1, 0, W - 1)
        x2 = np.clip(x2, 0, W - 1)
        y1 = np.clip(y1, 0, H - 1)
        y2 = np.clip(y2, 0, H - 1)

        # Draw line
        cv2.line(mask, (x1, y1), (x2, y2), 1, thickness=line_width)

    return mask


def create_full_ecg_mask(csv_path, image_shape, mapper):
    """
    Create complete segmentation mask for all 12 leads.

    Args:
        csv_path: Path to ground truth CSV
        image_shape: (height, width) of image
        mapper: SignalToPixelMapper instance

    Returns:
        mask: Binary mask [H, W] with all traces
    """
    # Load ground truth signals
    df = pd.read_csv(csv_path)

    H, W = image_shape
    full_mask = np.zeros((H, W), dtype=np.uint8)

    # Process each lead
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    for lead_name in leads:
        if lead_name not in df.columns:
            continue

        # Get signal values (mV) - may contain NaNs
        signal_mv = df[lead_name].values

        # Skip if ALL NaNs
        if np.all(np.isnan(signal_mv)):
            continue

        try:
            # Convert to pixel positions (mapper handles NaNs internally)
            x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

            # Filter out any remaining invalid positions
            valid_mask = (y_pos >= 0) & (y_pos < H) & (x_pos >= 0) & (x_pos < W)
            valid_mask &= ~np.isnan(y_pos) & ~np.isnan(x_pos)

            if valid_mask.sum() < 10:  # Need at least 10 valid points
                continue

            x_pos = x_pos[valid_mask]
            y_pos = y_pos[valid_mask]

            # Create mask for this lead (thicker lines for better learning)
            lead_mask = create_trace_mask(image_shape, x_pos, y_pos, line_width=10)

            # Add to full mask
            full_mask = np.maximum(full_mask, lead_mask)

        except Exception as e:
            # Silently skip problematic leads
            continue

    # Also process Lead II rhythm strip (row 3)
    if 'II' in df.columns:
        try:
            signal_mv = df['II'].values

            # Convert to pixels (mapper handles NaNs internally)
            x_pos, y_pos = mapper.signal_to_pixels('II_rhythm', signal_mv)

            # Filter invalid positions
            valid_mask = (y_pos >= 0) & (y_pos < H) & (x_pos >= 0) & (x_pos < W)
            valid_mask &= ~np.isnan(y_pos) & ~np.isnan(x_pos)

            if valid_mask.sum() >= 10:
                x_pos = x_pos[valid_mask]
                y_pos = y_pos[valid_mask]
                rhythm_mask = create_trace_mask(image_shape, x_pos, y_pos, line_width=10)
                full_mask = np.maximum(full_mask, rhythm_mask)
        except:
            pass

    return full_mask


def main():
    """Generate segmentation masks for all training images."""

    data_root = Path('data/train')
    output_dir = Path('data/stage2_masks')
    output_dir.mkdir(exist_ok=True, parents=True)

    # Standard image size (matching clean -0001.png images)
    image_size = (2200, 1700)  # (width, height)

    # Create mapper
    mapper = SignalToPixelMapper(image_width=image_size[0], image_height=image_size[1])

    # Collect patient directories
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    print(f"Generating segmentation masks for {len(patient_dirs)} patients...")
    print(f"Output directory: {output_dir}\n")

    # Track statistics
    successful = 0
    failed = 0

    # Process each patient
    for patient_dir in tqdm(patient_dirs, desc="Processing patients"):
        patient_id = patient_dir.name

        # Paths
        clean_path = patient_dir / f'{patient_id}-0001.png'
        csv_path = patient_dir / f'{patient_id}.csv'

        if not clean_path.exists() or not csv_path.exists():
            failed += 1
            continue

        try:
            # Load image to get size
            img = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                failed += 1
                continue

            # Resize to standard size
            img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
            img_shape = (img.shape[0], img.shape[1])  # (H, W)

            # Create segmentation mask
            mask = create_full_ecg_mask(csv_path, img_shape, mapper)

            # Save mask
            mask_path = output_dir / f'{patient_id}_mask.png'
            cv2.imwrite(str(mask_path), mask * 255)  # Save as 0-255

            successful += 1

        except Exception as e:
            print(f"\n✗ Error processing {patient_id}: {e}")
            failed += 1
            continue

    print(f"\n{'='*70}")
    print(f"Segmentation Mask Generation Complete")
    print(f"{'='*70}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"  Output directory: {output_dir}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
