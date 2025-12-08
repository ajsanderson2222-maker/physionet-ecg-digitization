#!/usr/bin/env python3
"""
Visualize Stage 2 predictions overlaid with ground truth to debug SNR issues.
"""

import sys
sys.path.insert(0, 'src')

import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from stage2_unet_improved import AttentionUNet
from signal_to_pixel_mapper import SignalToPixelMapper


def extract_signal_from_mask(mask, lead_name, mapper, sample_rate=1025):
    """Extract ECG signal from segmentation mask."""
    H, W = mask.shape

    # Get lead position (row, col)
    if lead_name in mapper.LEAD_LAYOUT:
        row, col = mapper.LEAD_LAYOUT[lead_name]
        is_rhythm_strip = False
    elif lead_name == 'II_rhythm':
        row = 3
        col = 0
        is_rhythm_strip = True
    else:
        raise ValueError(f"Unknown lead: {lead_name}")

    # Determine X-range for this lead
    if is_rhythm_strip:
        x_start = 0
        x_end = W
        duration = mapper.RHYTHM_DURATION  # 10 seconds
    else:
        col_width = W / mapper.NUM_COLS
        x_start = int(col * col_width)
        x_end = int((col + 1) * col_width)
        duration = mapper.SEGMENT_DURATION  # 2.5 seconds

    # Extract Y-position for each X column (center of mass)
    num_samples = int(duration * sample_rate)
    x_positions = np.linspace(x_start, x_end - 1, num_samples)
    y_positions = np.zeros(num_samples)

    for i, x in enumerate(x_positions):
        x_int = int(x)
        if x_int < 0 or x_int >= W:
            y_positions[i] = np.nan
            continue

        # Get column from mask
        column = mask[:, x_int]

        # Find center of mass of trace pixels
        trace_pixels = np.where(column > 0.5)[0]

        if len(trace_pixels) == 0:
            # No trace found - use baseline
            baseline_y = mapper.BASELINES[row]
            y_positions[i] = baseline_y
        else:
            # Center of mass
            y_positions[i] = trace_pixels.mean()

    # Convert Y-positions to mV
    baseline_y = mapper.BASELINES[row]
    signal_mv = (baseline_y - y_positions) / mapper.PIXELS_PER_MV

    return signal_mv, x_positions, y_positions


def visualize_patient(model, patient_dir, mapper, device, output_dir):
    """Create comprehensive visualization for one patient."""
    patient_id = patient_dir.name

    # Load clean image
    img_path = patient_dir / f'{patient_id}-0001.png'
    if not img_path.exists():
        print(f"Image not found: {img_path}")
        return

    # Load ground truth
    csv_path = patient_dir / f'{patient_id}.csv'
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)

    # Load image
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to model input size
    img_resized = cv2.resize(img_rgb, (2200, 1700))

    # Normalize
    img_normalized = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_normalized = (img_normalized - mean) / std

    # To tensor [1, 3, H, W]
    img_tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    # Inference
    with torch.no_grad():
        mask_pred = model(img_tensor).squeeze(0).cpu().numpy()  # [12, H, W]

    # Threshold to binary
    mask_binary = (mask_pred > 0.5).astype(np.uint8)

    print(f"\nProcessing {patient_id}...")
    print(f"  Mask shape: {mask_pred.shape}")
    print(f"  Mask range: [{mask_pred.min():.3f}, {mask_pred.max():.3f}]")

    # Count non-zero pixels per channel
    for i in range(12):
        nonzero = (mask_binary[i] > 0).sum()
        total = mask_binary[i].size
        pct = 100 * nonzero / total
        print(f"  Channel {i:2d}: {nonzero:7d} / {total:7d} ({pct:5.2f}%) non-zero pixels")

    # ==========================================================================
    # 1. Overview: All predicted masks
    # ==========================================================================
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Patient {patient_id}: Predicted Masks (12 Channels)', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        # Show predicted mask
        ax.imshow(img_resized, alpha=0.5)
        ax.imshow(mask_pred[i], alpha=0.5, cmap='hot')
        ax.set_title(f'{lead_name} (Channel {i})')
        ax.axis('off')

    plt.tight_layout()
    output_path = output_dir / f'{patient_id}_masks_predicted.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    # ==========================================================================
    # 2. Ground truth overlays
    # ==========================================================================
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Patient {patient_id}: Ground Truth Signals', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        ax.imshow(img_resized, alpha=0.8)

        if lead_name in df.columns:
            signal_mv = df[lead_name].values

            try:
                x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

                # Filter valid
                valid = (x_pos >= 0) & (x_pos < 2200) & (y_pos >= 0) & (y_pos < 1700)
                valid &= ~np.isnan(y_pos)

                x_pos = x_pos[valid]
                y_pos = y_pos[valid]

                ax.scatter(x_pos, y_pos, c='lime', s=1, alpha=0.8, label='GT')
            except Exception as e:
                ax.text(0.5, 0.5, f'Error: {str(e)}', transform=ax.transAxes,
                       ha='center', va='center', color='red')

        ax.set_title(f'{lead_name}')
        ax.axis('off')

    plt.tight_layout()
    output_path = output_dir / f'{patient_id}_ground_truth.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    # ==========================================================================
    # 3. Prediction vs Ground Truth Overlay
    # ==========================================================================
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Patient {patient_id}: Prediction (Red) vs Ground Truth (Green)', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        ax.imshow(img_resized, alpha=0.6)

        # Show predicted mask
        mask_overlay = np.zeros_like(img_resized)
        mask_overlay[mask_binary[i] > 0] = [255, 0, 0]  # Red for prediction
        ax.imshow(mask_overlay, alpha=0.4)

        # Overlay ground truth
        if lead_name in df.columns:
            signal_mv = df[lead_name].values

            try:
                x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

                # Filter valid
                valid = (x_pos >= 0) & (x_pos < 2200) & (y_pos >= 0) & (y_pos < 1700)
                valid &= ~np.isnan(y_pos)

                x_pos = x_pos[valid]
                y_pos = y_pos[valid]

                ax.scatter(x_pos, y_pos, c='lime', s=2, alpha=0.8, label='GT')
            except:
                pass

        ax.set_title(f'{lead_name}')
        ax.axis('off')

    plt.tight_layout()
    output_path = output_dir / f'{patient_id}_overlay.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    # ==========================================================================
    # 4. Extracted signals vs Ground Truth (time series plots)
    # ==========================================================================
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    fig.suptitle(f'Patient {patient_id}: Extracted Signals vs Ground Truth', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        if lead_name not in df.columns:
            ax.text(0.5, 0.5, f'{lead_name}\nNo data', transform=ax.transAxes,
                   ha='center', va='center')
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        gt_signal = df[lead_name].values

        try:
            # Extract from predicted mask
            pred_signal, x_positions, y_positions = extract_signal_from_mask(
                mask_binary[i], lead_name, mapper, sample_rate=1025
            )

            # Match lengths
            min_len = min(len(pred_signal), len(gt_signal))
            pred_signal = pred_signal[:min_len]
            gt_segment = gt_signal[:min_len]

            # Remove NaNs
            valid_mask = ~np.isnan(pred_signal) & ~np.isnan(gt_segment)

            t = np.arange(min_len) / 1025.0  # Time in seconds

            ax.plot(t[valid_mask], gt_segment[valid_mask], 'g-', label='Ground Truth', linewidth=1, alpha=0.7)
            ax.plot(t[valid_mask], pred_signal[valid_mask], 'r-', label='Predicted', linewidth=1, alpha=0.7)
            ax.set_title(f'{lead_name}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('mV')
            ax.legend(loc='upper right', fontsize=8)
            ax.grid(True, alpha=0.3)

        except Exception as e:
            ax.text(0.5, 0.5, f'{lead_name}\nError: {str(e)[:30]}',
                   transform=ax.transAxes, ha='center', va='center', color='red')
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    output_path = output_dir / f'{patient_id}_signals.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    # ==========================================================================
    # 5. Per-lead zoom views (image space)
    # ==========================================================================
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle(f'Patient {patient_id}: Per-Lead Zoom (Red=Pred, Green=GT)', fontsize=16)

    for i, (ax, lead_name) in enumerate(zip(axes.flat, leads)):
        # Get lead region
        if lead_name in mapper.LEAD_LAYOUT:
            row, col = mapper.LEAD_LAYOUT[lead_name]

            # Calculate region
            row_height = 1700 / 4
            col_width = 2200 / 4

            y_start = int(row * row_height)
            y_end = int((row + 1) * row_height)
            x_start = int(col * col_width)
            x_end = int((col + 1) * col_width)

            # Crop image and mask
            img_crop = img_resized[y_start:y_end, x_start:x_end]
            mask_crop = mask_binary[i, y_start:y_end, x_start:x_end]

            # Show
            ax.imshow(img_crop, alpha=0.7)

            # Overlay prediction (red)
            mask_overlay = np.zeros_like(img_crop)
            mask_overlay[mask_crop > 0] = [255, 0, 0]
            ax.imshow(mask_overlay, alpha=0.5)

            # Overlay ground truth (green)
            if lead_name in df.columns:
                signal_mv = df[lead_name].values

                try:
                    x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

                    # Adjust to crop coordinates
                    x_crop = x_pos - x_start
                    y_crop = y_pos - y_start

                    # Filter valid
                    valid = (x_crop >= 0) & (x_crop < (x_end - x_start))
                    valid &= (y_crop >= 0) & (y_crop < (y_end - y_start))
                    valid &= ~np.isnan(y_crop)

                    x_crop = x_crop[valid]
                    y_crop = y_crop[valid]

                    ax.scatter(x_crop, y_crop, c='lime', s=3, alpha=0.9)
                except:
                    pass

            ax.set_title(f'{lead_name} (Row {row}, Col {col})')
            ax.axis('off')

    plt.tight_layout()
    output_path = output_dir / f'{patient_id}_zoom.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize Stage 2 predictions')
    parser.add_argument('--checkpoint', type=str, default='models/models/stage2_improved_best.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--num-patients', type=int, default=5,
                        help='Number of patients to visualize')
    parser.add_argument('--output-dir', type=str, default='models/stage2_debug_visualizations',
                        help='Output directory for visualizations')
    args = parser.parse_args()

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load model
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get model configuration
    checkpoint_args = checkpoint.get('args', {})
    out_channels = checkpoint_args.get('out_channels', 12)
    base_filters = checkpoint_args.get('base_filters', 32)
    use_attention = checkpoint_args.get('use_attention', True)
    num_leads = 12 if checkpoint_args.get('multi_channel', True) else None

    model = AttentionUNet(
        in_channels=3,
        out_channels=out_channels,
        base_filters=base_filters,
        use_attention=use_attention,
        num_leads=num_leads
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded model (epoch {checkpoint['epoch']}, val_dice: {checkpoint['val_dice']:.4f})\n")

    # Create mapper
    mapper = SignalToPixelMapper(image_width=2200, image_height=1700)

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Output directory: {output_dir}\n")

    # Get patient directories
    data_root = Path('data/train')
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    patient_dirs = patient_dirs[:args.num_patients]

    print(f"Visualizing {len(patient_dirs)} patients...")
    print("="*70)

    for patient_dir in patient_dirs:
        visualize_patient(model, patient_dir, mapper, device, output_dir)

    print("\n" + "="*70)
    print(f"Done! Visualizations saved to: {output_dir}")
    print("="*70)


if __name__ == '__main__':
    main()
