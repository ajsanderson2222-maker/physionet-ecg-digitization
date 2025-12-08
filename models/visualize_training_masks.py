#!/usr/bin/env python3
"""
Visualize training masks to verify they're being generated correctly.
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from signal_to_pixel_mapper import SignalToPixelMapper


def create_multichannel_mask(csv_path, image_shape, line_width=10):
    """Generate 12-channel mask from CSV (same as training)."""
    H, W = image_shape
    df = pd.read_csv(csv_path)

    mapper = SignalToPixelMapper(image_width=W, image_height=H)
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    masks = np.zeros((12, H, W), dtype=np.float32)

    for lead_idx, lead_name in enumerate(leads):
        if lead_name not in df.columns:
            continue

        signal_mv = df[lead_name].values

        if np.all(np.isnan(signal_mv)):
            continue

        try:
            x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

            # Filter valid positions
            valid = (x_pos >= 0) & (x_pos < W) & (y_pos >= 0) & (y_pos < H)
            valid &= ~np.isnan(y_pos)
            x_pos = x_pos[valid]
            y_pos = y_pos[valid]

            if len(x_pos) < 10:
                continue

            # Binary mask with thick lines
            for i in range(len(x_pos) - 1):
                x1, y1 = int(x_pos[i]), int(y_pos[i])
                x2, y2 = int(x_pos[i+1]), int(y_pos[i+1])
                cv2.line(masks[lead_idx], (x1, y1), (x2, y2), 1.0, thickness=line_width)

        except Exception as e:
            print(f"  Error for lead {lead_name}: {e}")
            continue

    return masks


def visualize_masks(patient_id, line_width=10):
    """Visualize training masks for one patient."""
    patient_dir = Path(f'data/train/{patient_id}')

    # Load image
    img_path = patient_dir / f'{patient_id}-0001.png'
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to standard size
    img_resized = cv2.resize(img_rgb, (2200, 1700))

    # Generate masks
    csv_path = patient_dir / f'{patient_id}.csv'
    masks = create_multichannel_mask(csv_path, (1700, 2200), line_width=line_width)

    # Statistics
    print(f"\nPatient {patient_id} (line_width={line_width}):")
    total_nonzero = 0
    for i in range(12):
        nonzero = (masks[i] > 0).sum()
        total = masks[i].size
        pct = 100 * nonzero / total
        total_nonzero += nonzero
        print(f"  Channel {i:2d}: {nonzero:7d} / {total:7d} ({pct:5.2f}%) non-zero pixels")

    total_pixels = masks.size
    total_pct = 100 * total_nonzero / total_pixels
    print(f"  TOTAL:     {total_nonzero:7d} / {total_pixels:7d} ({total_pct:5.2f}%) non-zero pixels")

    # Visualize
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Patient {patient_id}: Training Masks (line_width={line_width})', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        # Overlay mask on image
        ax.imshow(img_resized, alpha=0.6)

        # Show mask in red
        mask_overlay = np.zeros_like(img_resized)
        mask_overlay[masks[i] > 0] = [255, 0, 0]
        ax.imshow(mask_overlay, alpha=0.5)

        nonzero = (masks[i] > 0).sum()
        pct = 100 * nonzero / masks[i].size
        ax.set_title(f'{lead_name} (Channel {i})\n{nonzero} pixels ({pct:.2f}%)')
        ax.axis('off')

    plt.tight_layout()
    output_path = f'models/stage2_debug_visualizations/{patient_id}_training_masks_w{line_width}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    output_dir = Path('models/stage2_debug_visualizations')
    output_dir.mkdir(exist_ok=True, parents=True)

    # Test with different line widths
    patient_id = '1006427285'

    print("="*70)
    print("Visualizing Training Masks")
    print("="*70)

    for line_width in [5, 10, 15, 20]:
        visualize_masks(patient_id, line_width=line_width)

    print("\n" + "="*70)
    print("Analysis:")
    print("="*70)
    print("- Check if masks look reasonable (should cover ECG traces)")
    print("- Line width controls mask thickness")
    print("- Typical ECG traces are ~2-3 pixels wide in the image")
    print("- Recommended line_width: 10-15 for training")
    print("="*70)


if __name__ == '__main__':
    main()
