#!/usr/bin/env python3
"""
Stage 2: Fixed Training Script

Key improvements:
1. Aggressive Tversky loss (alpha=0.8) to penalize missed traces
2. Increased line width (default 20) for thicker training masks
3. Higher Tversky weight (0.6) in combined loss
4. Better default hyperparameters
"""

import sys
sys.path.insert(0, 'src')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
import argparse

# Import from existing modules
from stage2_train_improved import ECGMultiChannelDataset, dice_coefficient
from stage2_unet_improved import AttentionUNet, FocalLoss, DiceLoss


# =============================================================================
# Improved Tversky Loss
# =============================================================================

class TverskyLossAggressive(nn.Module):
    """
    Aggressive Tversky Loss for extreme class imbalance.
    alpha=0.8 heavily penalizes false negatives (missed ECG traces)
    """
    def __init__(self, alpha=0.8, beta=0.2, smooth=1.0):
        super().__init__()
        self.alpha = alpha  # Penalty for false negatives (missing traces)
        self.beta = beta    # Penalty for false positives (wrong predictions)
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        TP = (pred_flat * target_flat).sum()
        FP = ((1 - target_flat) * pred_flat).sum()
        FN = (target_flat * (1 - pred_flat)).sum()

        tversky = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
        return 1.0 - tversky


class CombinedLossFixed(nn.Module):
    """
    Fixed combined loss with emphasis on Tversky.

    Tversky weight = 0.6 (was 0.2) - heavily penalize missed traces
    Focal weight = 0.2 (was 0.5)
    Dice weight = 0.2 (was 0.3)
    """
    def __init__(self, focal_weight=0.2, dice_weight=0.2, tversky_weight=0.6,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss()
        self.tversky = TverskyLossAggressive(alpha=0.8, beta=0.2)

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight

        print(f"Loss configuration:")
        print(f"  Focal weight: {focal_weight}")
        print(f"  Dice weight: {dice_weight}")
        print(f"  Tversky weight: {tversky_weight} (alpha=0.8, beta=0.2)")

    def forward(self, pred, target):
        loss = 0.0
        if self.focal_weight > 0:
            loss += self.focal_weight * self.focal(pred, target)
        if self.dice_weight > 0:
            loss += self.dice_weight * self.dice(pred, target)
        if self.tversky_weight > 0:
            loss += self.tversky_weight * self.tversky(pred, target)
        return loss


# =============================================================================
# Enhanced Training Functions
# =============================================================================

def calculate_sparsity(pred, threshold=0.5):
    """Calculate % of non-zero predictions."""
    pred_binary = (pred > threshold).float()
    return 100.0 * pred_binary.mean().item()


def train_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    """Train for one epoch with enhanced metrics."""
    model.train()

    total_loss = 0.0
    total_dice = 0.0
    total_sparsity = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        optimizer.zero_grad()
        outputs = model(images)

        loss = criterion(outputs, masks)

        loss.backward()

        # Gradient clipping
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        dice = dice_coefficient(outputs, masks)
        sparsity = calculate_sparsity(outputs)

        total_loss += loss.item()
        total_dice += dice
        total_sparsity += sparsity
        n_batches += 1

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{dice:.4f}',
            'sparse%': f'{sparsity:.2f}'
        })

    return (total_loss / n_batches,
            total_dice / n_batches,
            total_sparsity / n_batches)


def validate(model, loader, criterion, device):
    """Validate the model with enhanced metrics."""
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_sparsity = 0.0
    n_batches = 0

    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            dice = dice_coefficient(outputs, masks)
            sparsity = calculate_sparsity(outputs)

            total_loss += loss.item()
            total_dice += dice
            total_sparsity += sparsity
            n_batches += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice:.4f}',
                'sparse%': f'{sparsity:.2f}'
            })

    return (total_loss / n_batches,
            total_dice / n_batches,
            total_sparsity / n_batches)


def main():
    parser = argparse.ArgumentParser(description='Train Fixed Stage 2 Model')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--image-size', type=int, default=512, help='Image size')
    parser.add_argument('--base-filters', type=int, default=32, help='Base filters')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--line-width', type=int, default=20, help='Mask line width (increased from 10)')
    parser.add_argument('--use-gaussian', action='store_true', help='Use Gaussian heatmaps')
    parser.add_argument('--sigma', type=float, default=7.0, help='Gaussian sigma')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("="*70)
    print("Stage 2: FIXED Training")
    print("="*70)
    print(f"Using device: {device}")
    print(f"\nConfiguration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Line width: {args.line_width} (INCREASED for thicker masks)")
    print(f"  Patience: {args.patience}")
    print(f"  Use Gaussian: {args.use_gaussian}")
    print()

    # Create datasets
    train_dataset = ECGMultiChannelDataset(
        data_root='data/train',
        image_size=(args.image_size, args.image_size),
        use_clean_images=True,
        augment=True,
        split='train',
        train_ratio=0.9,
        line_width=args.line_width,
        use_gaussian=args.use_gaussian,
        sigma=args.sigma
    )

    val_dataset = ECGMultiChannelDataset(
        data_root='data/train',
        image_size=(args.image_size, args.image_size),
        use_clean_images=True,
        augment=False,
        split='val',
        train_ratio=0.9,
        line_width=args.line_width,
        use_gaussian=args.use_gaussian,
        sigma=args.sigma
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}\n")

    # Create model
    model = AttentionUNet(
        in_channels=3,
        out_channels=12,
        base_filters=args.base_filters,
        use_attention=True,
        num_leads=12
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")

    # FIXED Loss function
    criterion = CombinedLossFixed(
        focal_weight=0.2,
        dice_weight=0.2,
        tversky_weight=0.6,  # INCREASED (was 0.2)
        focal_alpha=0.25,
        focal_gamma=2.0
    )
    print()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr * 10,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy='cos'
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
    print("Target metrics:")
    print("  - Validation Dice > 0.80 (current model: 0.47)")
    print("  - Prediction sparsity ~0.30% (current model: ~0.05%)")
    print("="*70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 70)

        train_loss, train_dice, train_sparse = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        print(f"Train Loss: {train_loss:.4f} | Dice: {train_dice:.4f} | Sparsity: {train_sparse:.2f}%")

        val_loss, val_dice, val_sparse = validate(model, val_loader, criterion, device)
        print(f"Val   Loss: {val_loss:.4f} | Dice: {val_dice:.4f} | Sparsity: {val_sparse:.2f}%")

        # Check if improved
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

            checkpoint_path = output_dir / 'stage2_fixed_best.pth'
            torch.save(checkpoint, checkpoint_path)

            status = ""
            if val_dice >= 0.80:
                status = "🎉 EXCELLENT!"
            elif val_dice >= 0.70:
                status = "✓ Good progress"
            elif val_dice >= 0.50:
                status = "○ Improving"

            print(f"✓ Saved best model (val_loss: {val_loss:.4f}, val_dice: {val_dice:.4f}) {status}")
        else:
            patience_counter += 1
            print(f"No improvement (patience: {patience_counter}/{args.patience})")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    print("\n" + "="*70)
    print("Training Complete")
    print("="*70)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation dice: {best_val_dice:.4f}")
    print(f"Model saved to: {output_dir / 'stage2_fixed_best.pth'}")

    if best_val_dice >= 0.80:
        print("✅ SUCCESS: Reached target Dice > 0.80")
    elif best_val_dice >= 0.70:
        print("✓ GOOD: Dice > 0.70 (close to target)")
    else:
        print(f"⚠ NEEDS MORE WORK: Dice {best_val_dice:.4f} < 0.80 target")

    print("="*70)


if __name__ == '__main__':
    main()
