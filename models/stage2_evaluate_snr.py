#!/usr/bin/env python3
"""
Stage 2: Evaluate U-Net SNR Performance

Extracts ECG signals from segmentation masks and calculates SNR vs ground truth.
"""

import sys
sys.path.insert(0, 'src')

import torch
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse

from stage2_unet_improved import AttentionUNet
from signal_to_pixel_mapper import SignalToPixelMapper


def extract_signal_from_mask(mask, lead_name, mapper, sample_rate=1025):
    """
    Extract ECG signal from segmentation mask.

    Args:
        mask: [H, W] binary segmentation mask (0-1)
        lead_name: Name of the lead ('I', 'II', etc.)
        mapper: SignalToPixelMapper instance
        sample_rate: Output sampling rate (Hz)

    Returns:
        signal_mv: Array of signal values in mV at sample_rate
    """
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

    return signal_mv


def calculate_snr(predicted_mv, ground_truth_mv, max_shift_samples=205):
    """
    Calculate SNR between predicted and ground truth signals.

    Implements the competition metric:
    - Allows time shift up to 0.2s (205 samples at 1025 Hz)
    - Removes DC offset
    - SNR = 10 * log10(signal_power / noise_power)

    Args:
        predicted_mv: Predicted signal array
        ground_truth_mv: Ground truth signal array
        max_shift_samples: Max allowed time shift (default: 205 = 0.2s at 1025 Hz)

    Returns:
        snr_db: SNR in dB
        best_shift: Best time shift in samples
    """
    # Handle NaNs
    valid_mask = ~np.isnan(predicted_mv) & ~np.isnan(ground_truth_mv)
    if valid_mask.sum() < 100:
        return -np.inf, 0

    pred = predicted_mv[valid_mask]
    gt = ground_truth_mv[valid_mask]

    # Remove DC offset
    pred = pred - pred.mean()
    gt = gt - gt.mean()

    # Find best time shift
    best_snr = -np.inf
    best_shift = 0

    for shift in range(-max_shift_samples, max_shift_samples + 1):
        if shift < 0:
            p = pred[-shift:]
            g = gt[:shift]
        elif shift > 0:
            p = pred[:-shift]
            g = gt[shift:]
        else:
            p = pred
            g = gt

        if len(p) < 100:
            continue

        # Compute SNR
        signal_power = np.mean(g ** 2)
        noise_power = np.mean((p - g) ** 2)

        if noise_power == 0:
            snr = 60.0  # Perfect match
        else:
            snr = 10 * np.log10(signal_power / noise_power)

        if snr > best_snr:
            best_snr = snr
            best_shift = shift

    return best_snr, best_shift


def evaluate_patient(model, patient_dir, mapper, device):
    """
    Evaluate SNR for a single patient.

    Args:
        model: Trained U-Net model
        patient_dir: Path to patient directory
        mapper: SignalToPixelMapper instance
        device: torch device

    Returns:
        snr_scores: Dict of {lead_name: snr_db}
    """
    patient_id = patient_dir.name

    # Load clean image
    img_path = patient_dir / f'{patient_id}-0001.png'
    if not img_path.exists():
        return {}

    # Load ground truth
    csv_path = patient_dir / f'{patient_id}.csv'
    if not csv_path.exists():
        return {}

    df = pd.read_csv(csv_path)

    # Load and preprocess image
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize to model input size
    img_resized = cv2.resize(img, (2200, 1700))

    # Normalize
    img_normalized = img_resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_normalized = (img_normalized - mean) / std

    # To tensor [1, 3, H, W]
    img_tensor = torch.from_numpy(img_normalized.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    # Inference
    with torch.no_grad():
        mask_pred = model(img_tensor).squeeze(0).cpu().numpy()  # [C, H, W] where C=12 or 1

    # Handle multi-channel or single-channel output
    if mask_pred.ndim == 3:
        # Multi-channel output [12, H, W]
        multi_channel = True
        num_channels = mask_pred.shape[0]
    else:
        # Single-channel output [H, W]
        multi_channel = False
        mask_pred = mask_pred[np.newaxis, ...]  # Add channel dim

    # Threshold to binary
    mask_binary = (mask_pred > 0.5).astype(np.uint8)

    # Extract signals for all leads
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    snr_scores = {}

    for lead_idx, lead_name in enumerate(leads):
        if lead_name not in df.columns:
            continue

        try:
            # Get appropriate mask for this lead
            if multi_channel and lead_idx < num_channels:
                # Use lead-specific channel
                lead_mask = mask_binary[lead_idx]
            else:
                # Use combined mask for all leads
                lead_mask = mask_binary[0]

            # Extract signal from mask
            pred_signal = extract_signal_from_mask(lead_mask, lead_name, mapper, sample_rate=1025)

            # Get ground truth
            gt_signal = df[lead_name].values

            # Remove NaNs from ground truth, keep only valid segment
            valid_mask = ~np.isnan(gt_signal)
            if valid_mask.sum() < 100:
                continue

            # Get first continuous segment
            valid_indices = np.where(valid_mask)[0]
            start_idx = valid_indices[0]
            end_idx = valid_indices[-1] + 1
            gt_segment = gt_signal[start_idx:end_idx]

            # Match lengths
            min_len = min(len(pred_signal), len(gt_segment))
            pred_signal = pred_signal[:min_len]
            gt_segment = gt_segment[:min_len]

            # Calculate SNR
            snr_db, shift = calculate_snr(pred_signal, gt_segment)
            snr_scores[lead_name] = snr_db

        except Exception as e:
            # Skip problematic leads
            continue

    return snr_scores


def main():
    parser = argparse.ArgumentParser(description='Evaluate Stage 2 U-Net SNR')
    parser.add_argument('--checkpoint', type=str, default='models/models/stage2_improved_best.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--num-patients', type=int, default=50,
                        help='Number of patients to evaluate (default: 50)')
    parser.add_argument('--use-val-split', action='store_true',
                        help='Use validation split (last 10%)')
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

    # Get model configuration from checkpoint if available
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

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"  Val Dice: {checkpoint['val_dice']:.4f}")
    print(f"  Out Channels: {out_channels}")
    print(f"  Base Filters: {base_filters}")
    print(f"  Use Attention: {use_attention}")
    print(f"  Multi-channel: {num_leads is not None}\n")

    # Create mapper
    mapper = SignalToPixelMapper(image_width=2200, image_height=1700)

    # Get patient directories
    data_root = Path('data/train')
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    # Select patients
    if args.use_val_split:
        # Use validation split (last 10%)
        n_train = int(len(patient_dirs) * 0.9)
        patient_dirs = patient_dirs[n_train:]
        print(f"Using validation split: {len(patient_dirs)} patients")

    patient_dirs = patient_dirs[:args.num_patients]
    print(f"Evaluating {len(patient_dirs)} patients...\n")

    # Evaluate all patients
    all_snr_scores = {}

    for patient_dir in tqdm(patient_dirs, desc='Evaluating'):
        patient_id = patient_dir.name
        snr_scores = evaluate_patient(model, patient_dir, mapper, device)

        if snr_scores:
            all_snr_scores[patient_id] = snr_scores

    # Aggregate results
    print("\n" + "="*70)
    print("SNR Evaluation Results")
    print("="*70)

    # Per-lead average
    lead_snrs = {}
    for patient_scores in all_snr_scores.values():
        for lead, snr in patient_scores.items():
            if lead not in lead_snrs:
                lead_snrs[lead] = []
            if np.isfinite(snr):
                lead_snrs[lead].append(snr)

    print("\nPer-Lead SNR (dB):")
    for lead in ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
        if lead in lead_snrs and len(lead_snrs[lead]) > 0:
            mean_snr = np.mean(lead_snrs[lead])
            std_snr = np.std(lead_snrs[lead])
            print(f"  {lead:3s}: {mean_snr:6.2f} ± {std_snr:5.2f} dB  (n={len(lead_snrs[lead])})")

    # Overall average
    all_snrs = [snr for scores in all_snr_scores.values() for snr in scores.values() if np.isfinite(snr)]
    if all_snrs:
        mean_snr = np.mean(all_snrs)
        std_snr = np.std(all_snrs)
        median_snr = np.median(all_snrs)

        print(f"\n{'='*70}")
        print(f"Overall Performance:")
        print(f"{'='*70}")
        print(f"  Mean SNR:   {mean_snr:6.2f} ± {std_snr:5.2f} dB")
        print(f"  Median SNR: {median_snr:6.2f} dB")
        print(f"  Total measurements: {len(all_snrs)}")
        print(f"  Patients evaluated: {len(all_snr_scores)}")
        print(f"\n  Target SNR: 21.00 dB (competition leader)")

        if mean_snr >= 21.0:
            print(f"  🎉 EXCEEDED TARGET! (+{mean_snr - 21.0:.2f} dB)")
        elif mean_snr >= 18.0:
            print(f"  ✓ Good performance ({21.0 - mean_snr:.2f} dB below target)")
        elif mean_snr >= 15.0:
            print(f"  ○ Moderate performance ({21.0 - mean_snr:.2f} dB below target)")
        else:
            print(f"  ✗ Needs improvement ({21.0 - mean_snr:.2f} dB below target)")

        print(f"{'='*70}")
    else:
        print("\nNo valid SNR measurements!")


if __name__ == '__main__':
    main()
