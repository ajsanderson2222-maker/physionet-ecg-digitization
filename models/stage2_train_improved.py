#!/usr/bin/env python3
"""
Stage 2: Improved Training Script

Features:
1. Attention U-Net with multi-channel output (12 leads)
2. Focal + Dice + Tversky loss
3. Better augmentation
4. Learning rate scheduling with warmup
5. Gradient clipping
"""

import sys
sys.path.insert(0, 'src')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
import cv2
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2

from stage2_unet_improved import (
    AttentionUNet, CombinedLossImproved, FocalLoss, DiceLoss
)
from signal_to_pixel_mapper import SignalToPixelMapper


# =============================================================================
# Multi-Channel Dataset (12 leads separately)
# =============================================================================

class ECGMultiChannelDataset(Dataset):
    """
    Dataset with multi-channel masks (one per lead).

    Returns:
        image: [3, H, W] RGB image tensor
        mask: [12, H, W] per-lead segmentation masks
    """

    LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    def __init__(self, data_root='data/train', image_size=(512, 512),
                 use_clean_images=True, augment=True, split='train',
                 train_ratio=0.9, line_width=10, use_gaussian=False, sigma=7.0):
        """
        Args:
            data_root: Root directory with patient data
            image_size: Target size (height, width)
            use_clean_images: Use -0001.png (clean) images
            augment: Apply augmentation
            split: 'train' or 'val'
            train_ratio: Train/val split ratio
            line_width: Line width for binary masks
            use_gaussian: Use Gaussian heatmaps instead of binary
            sigma: Gaussian sigma (if use_gaussian=True)
        """
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.use_clean_images = use_clean_images
        self.augment = augment and (split == 'train')
        self.line_width = line_width
        self.use_gaussian = use_gaussian
        self.sigma = sigma

        # Create mapper for generating masks on-the-fly
        self.mapper = SignalToPixelMapper(image_width=2200, image_height=1700)

        # Collect patient directories
        self.samples = []
        patient_dirs = sorted([d for d in self.data_root.iterdir() if d.is_dir()])

        for patient_dir in patient_dirs:
            patient_id = patient_dir.name

            # Check if required files exist
            if use_clean_images:
                image_path = patient_dir / f'{patient_id}-0001.png'
            else:
                image_path = patient_dir / f'{patient_id}-0003.png'

            csv_path = patient_dir / f'{patient_id}.csv'

            if image_path.exists() and csv_path.exists():
                self.samples.append({
                    'patient_id': patient_id,
                    'image_path': str(image_path),
                    'csv_path': str(csv_path)
                })

        # Train/val split
        n_train = int(len(self.samples) * train_ratio)
        if split == 'train':
            self.samples = self.samples[:n_train]
        else:
            self.samples = self.samples[n_train:]

        # Augmentation
        if self.augment:
            self.transform = A.Compose([
                A.Resize(height=image_size[0], width=image_size[1]),
                A.RandomResizedCrop(size=image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05), p=0.5),
                A.HorizontalFlip(p=0.3),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.GaussNoise(std_range=(0.01, 0.03), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=image_size[0], width=image_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

        print(f"Created {split} dataset with {len(self.samples)} samples (multi-channel, line_width={line_width})")

    def _create_multichannel_mask(self, csv_path, image_shape):
        """Generate 12-channel mask from CSV."""
        H, W = image_shape
        df = pd.read_csv(csv_path)
        masks = np.zeros((12, H, W), dtype=np.float32)

        for lead_idx, lead_name in enumerate(self.LEADS):
            if lead_name not in df.columns:
                continue

            signal_mv = df[lead_name].values

            if np.all(np.isnan(signal_mv)):
                continue

            try:
                x_pos, y_pos = self.mapper.signal_to_pixels(lead_name, signal_mv)

                # Filter valid positions
                valid = (x_pos >= 0) & (x_pos < W) & (y_pos >= 0) & (y_pos < H)
                valid &= ~np.isnan(y_pos)
                x_pos = x_pos[valid]
                y_pos = y_pos[valid]

                if len(x_pos) < 10:
                    continue

                if self.use_gaussian:
                    # Gaussian heatmap
                    for x, y in zip(x_pos, y_pos):
                        y_coords = np.arange(H)
                        gaussian = np.exp(-((y_coords - y) ** 2) / (2 * self.sigma ** 2))
                        masks[lead_idx, :, int(x)] = np.maximum(masks[lead_idx, :, int(x)], gaussian)
                else:
                    # Binary mask with thick lines
                    for i in range(len(x_pos) - 1):
                        x1, y1 = int(x_pos[i]), int(y_pos[i])
                        x2, y2 = int(x_pos[i+1]), int(y_pos[i+1])
                        cv2.line(masks[lead_idx], (x1, y1), (x2, y2), 1.0, thickness=self.line_width)

            except Exception:
                continue

        return masks

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image
        image = cv2.imread(sample['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize to standard size for mask generation
        image_resized = cv2.resize(image, (2200, 1700))

        # Generate multi-channel mask
        mask = self._create_multichannel_mask(sample['csv_path'], (1700, 2200))

        # Resize mask to target size
        mask_resized = np.zeros((12, self.image_size[0], self.image_size[1]), dtype=np.float32)
        for i in range(12):
            mask_resized[i] = cv2.resize(mask[i], (self.image_size[1], self.image_size[0]),
                                          interpolation=cv2.INTER_LINEAR)

        # Resize image
        image_resized = cv2.resize(image_resized, (self.image_size[1], self.image_size[0]))

        # Apply augmentation (only to image, mask is generated fresh)
        transformed = self.transform(image=image_resized)
        image_tensor = transformed['image']

        # Convert mask to tensor
        mask_tensor = torch.from_numpy(mask_resized).float()

        return {
            'image': image_tensor,
            'mask': mask_tensor,
            'patient_id': sample['patient_id']
        }


# =============================================================================
# Training Functions
# =============================================================================

def dice_coefficient(pred, target, threshold=0.5):
    """Calculate Dice coefficient per channel."""
    pred_binary = (pred > threshold).float()

    # Per-channel Dice
    dice_per_channel = []
    for c in range(pred.shape[1]):
        p = pred_binary[:, c].reshape(-1)
        t = target[:, c].reshape(-1)

        intersection = (p * t).sum()
        union = p.sum() + t.sum()

        if union == 0:
            dice_per_channel.append(1.0)
        else:
            dice_per_channel.append((2.0 * intersection / union).item())

    return np.mean(dice_per_channel)


def train_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    total_dice = 0.0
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
        total_loss += loss.item()
        total_dice += dice
        n_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{dice:.4f}'})

    return total_loss / n_batches, total_dice / n_batches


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

            outputs = model(images)
            loss = criterion(outputs, masks)

            dice = dice_coefficient(outputs, masks)
            total_loss += loss.item()
            total_dice += dice
            n_batches += 1

            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{dice:.4f}'})

    return total_loss / n_batches, total_dice / n_batches


def main():
    parser = argparse.ArgumentParser(description='Train Improved Stage 2 Model')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--image-size', type=int, default=512, help='Image size')
    parser.add_argument('--base-filters', type=int, default=32, help='Base filters')
    parser.add_argument('--num-workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--line-width', type=int, default=10, help='Mask line width')
    parser.add_argument('--use-gaussian', action='store_true', help='Use Gaussian heatmaps')
    parser.add_argument('--sigma', type=float, default=7.0, help='Gaussian sigma')
    parser.add_argument('--use-attention', action='store_true', default=True, help='Use attention gates')
    parser.add_argument('--multi-channel', action='store_true', default=True, help='Multi-channel output')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Configuration:")
    print(f"  Line width: {args.line_width}")
    print(f"  Use Gaussian: {args.use_gaussian}")
    print(f"  Use Attention: {args.use_attention}")
    print(f"  Multi-channel: {args.multi_channel}")
    print()

    # Create datasets
    out_channels = 12 if args.multi_channel else 1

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
        out_channels=out_channels,
        base_filters=args.base_filters,
        use_attention=args.use_attention,
        num_leads=12 if args.multi_channel else None
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")

    # Loss function - Focal + Dice + Tversky
    criterion = CombinedLossImproved(
        focal_weight=0.5,
        dice_weight=0.3,
        tversky_weight=0.2,
        focal_alpha=0.25,
        focal_gamma=2.0
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Learning rate scheduler with warmup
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
    print("Starting Improved Training")
    print("="*70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 70)

        train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")

        val_loss, val_dice = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")

        # Note: OneCycleLR steps per batch, not per epoch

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

            checkpoint_path = output_dir / 'stage2_improved_best.pth'
            torch.save(checkpoint, checkpoint_path)
            print(f"✓ Saved best model (val_loss: {val_loss:.4f}, val_dice: {val_dice:.4f})")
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
    print(f"Model saved to: {output_dir / 'stage2_improved_best.pth'}")
    print("="*70)


if __name__ == '__main__':
    main()
