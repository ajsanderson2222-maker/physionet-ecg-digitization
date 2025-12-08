#!/usr/bin/env python3
"""
Stage 2: Train U-Net for ECG Trace Segmentation

Trains segmentation model to detect ECG traces in images.
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
import argparse

# Import our modules
from stage2_dataset import ECGSegmentationDataset
from stage2_unet import ECGTraceUNet, CombinedLoss, DiceLoss


def dice_coefficient(pred, target, threshold=0.5):
    """
    Calculate Dice coefficient for evaluation.

    Args:
        pred: [B, 1, H, W] predicted probabilities
        target: [B, 1, H, W] ground truth binary mask

    Returns:
        dice: Dice coefficient (0-1, higher is better)
    """
    pred_binary = (pred > threshold).float()
    intersection = (pred_binary * target).sum()
    union = pred_binary.sum() + target.sum()

    if union == 0:
        return 1.0  # Both empty

    dice = (2.0 * intersection) / union
    return dice.item()


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, masks)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Metrics
        dice = dice_coefficient(outputs, masks)
        total_loss += loss.item()
        total_dice += dice
        n_batches += 1

        pbar.set_postfix({'loss': loss.item(), 'dice': dice})

    avg_loss = total_loss / n_batches
    avg_dice = total_dice / n_batches

    return avg_loss, avg_dice


def validate(model, loader, criterion, device):
    """Validate the model."""
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    n_batches = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            # Forward pass
            outputs = model(images)

            # Compute loss
            loss = criterion(outputs, masks)

            # Metrics
            dice = dice_coefficient(outputs, masks)
            total_loss += loss.item()
            total_dice += dice
            n_batches += 1

            pbar.set_postfix({'loss': loss.item(), 'dice': dice})

    avg_loss = total_loss / n_batches
    avg_dice = total_dice / n_batches

    return avg_loss, avg_dice


def main():
    parser = argparse.ArgumentParser(description='Train Stage 2 U-Net')
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--image-size', type=int, default=512, help='Image size (square)')
    parser.add_argument('--base-filters', type=int, default=32, help='U-Net base filters')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Create datasets
    train_dataset = ECGSegmentationDataset(
        data_root='data/train',
        mask_dir='data/stage2_masks',
        image_size=(args.image_size, args.image_size),
        use_clean_images=True,
        augment=True,
        split='train',
        train_ratio=0.9
    )

    val_dataset = ECGSegmentationDataset(
        data_root='data/train',
        mask_dir='data/stage2_masks',
        image_size=(args.image_size, args.image_size),
        use_clean_images=True,
        augment=False,
        split='val',
        train_ratio=0.9
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}\n")

    # Create model
    model = ECGTraceUNet(
        in_channels=3,
        out_channels=1,
        base_filters=args.base_filters
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {trainable_params:,} trainable / {total_params:,} total\n")

    # Loss and optimizer
    criterion = CombinedLoss(dice_weight=0.5, bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # Training loop
    best_val_loss = float('inf')
    best_val_dice = 0.0
    patience_counter = 0
    output_dir = Path('models/models')
    output_dir.mkdir(exist_ok=True, parents=True)

    print("="*70)
    print("Starting Training")
    print("="*70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 70)

        # Train
        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")

        # Validate
        val_loss, val_dice = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_dice = val_dice
            patience_counter = 0

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_dice': val_dice,
                'args': vars(args)
            }

            checkpoint_path = output_dir / 'stage2_unet_best.pth'
            torch.save(checkpoint, checkpoint_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f}, val_dice: {val_dice:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement (patience: {patience_counter}/{args.patience})")

        # Early stopping
        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    print("\n" + "="*70)
    print("Training Complete")
    print("="*70)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation dice: {best_val_dice:.4f}")
    print(f"Model saved to: {checkpoint_path}")
    print("="*70)


if __name__ == '__main__':
    main()
