#!/usr/bin/env python3
"""
Stage 0: Simplified version using direct affine grid (better gradients)

Instead of computing homography via SVD (which kills gradients),
we'll directly regress the affine transformation matrix.
"""

import sys
sys.path.insert(0, 'src')

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import torchvision.models as models
import matplotlib.pyplot as plt

# Import dataset from existing code
from stage0_train_fast import Stage0Dataset, visualize_predictions


class Stage0NetSimple(nn.Module):
    """
    Simpler network that predicts affine transformation matrix directly.
    This has better gradient flow than SVD-based homography.
    """

    def __init__(self, pretrained=True):
        super().__init__()

        # ResNet18 backbone
        resnet = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Predict 6 affine parameters: [[a, b, tx], [c, d, ty]]
        # This is simpler than full homography but still handles rotation/scale/translation
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 6)
        )

        # Initialize to identity transform
        with torch.no_grad():
            self.fc[-1].weight.data.zero_()
            self.fc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32))

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input image
        Returns:
            theta: (B, 2, 3) affine transformation matrix
        """
        features = self.backbone(x)  # (B, 512, 1, 1)
        features = features.view(features.size(0), -1)  # (B, 512)
        theta_flat = self.fc(features)  # (B, 6)
        theta = theta_flat.view(-1, 2, 3)  # (B, 2, 3)
        return theta


def apply_affine_transform(images, theta):
    """
    Apply affine transformation using grid_sample (fully differentiable).

    Args:
        images: (B, C, H, W)
        theta: (B, 2, 3) affine matrix

    Returns:
        warped: (B, C, H, W)
    """
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    warped = F.grid_sample(images, grid, align_corners=False, padding_mode='border')
    return warped


def train_epoch(model, dataloader, optimizer, device, epoch, scaler):
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc=f'Epoch {epoch}')

    for batch in progress:
        distorted = batch['distorted'].to(device)
        clean = batch['clean'].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            # Predict affine transformation
            theta = model(distorted)

            # Apply transformation
            warped = apply_affine_transform(distorted, theta)

            # Simple reconstruction loss only
            loss = F.l1_loss(warped, clean)

        # Backward
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        progress.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(dataloader)


def validate(model, dataloader, device, return_samples=False):
    model.eval()
    total_loss = 0
    sample_batch = None

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for batch_idx, batch in enumerate(dataloader):
                distorted = batch['distorted'].to(device)
                clean = batch['clean'].to(device)

                theta = model(distorted)
                warped = apply_affine_transform(distorted, theta)

                loss = F.l1_loss(warped, clean)
                total_loss += loss.item()

                if return_samples and batch_idx == 0:
                    sample_batch = {
                        'distorted': distorted,
                        'clean': clean,
                        'warped': warped,
                        'theta': theta,
                    }

    if return_samples:
        return total_loss / len(dataloader), sample_batch
    return total_loss / len(dataloader)


def visualize_affine_predictions(distorted_img, clean_img, warped_img, theta, save_path):
    """Visualize affine transformation results."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Convert tensors
    distorted_np = distorted_img.detach().cpu().permute(1, 2, 0).numpy()
    clean_np = clean_img.detach().cpu().permute(1, 2, 0).numpy()
    warped_np = warped_img.detach().cpu().permute(1, 2, 0).numpy()
    theta_np = theta.detach().cpu().numpy()

    # 1. Distorted
    axes[0, 0].imshow(distorted_np)
    axes[0, 0].set_title('Distorted Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # 2. Warped
    axes[0, 1].imshow(warped_np)
    axes[0, 1].set_title('Warped Result', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    # 3. Clean
    axes[1, 0].imshow(clean_np)
    axes[1, 0].set_title('Clean Target', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # 4. Difference + theta
    diff = np.abs(warped_np - clean_np)
    diff_mean = diff.mean()
    axes[1, 1].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
    axes[1, 1].set_title(f'Difference (Mean: {diff_mean:.4f})', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    # Add theta info
    info_text = f"Affine matrix:\n{theta_np}"
    axes[1, 1].text(0.02, 0.98, info_text, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='top', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def main():
    # Hyperparameters
    batch_size = 32
    num_epochs = 30
    learning_rate = 1e-3  # Higher LR since we removed initialization bias
    image_size = (544, 424)
    num_workers = 4

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Find data
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent
    data_path = repo_root / 'data' / 'train'

    if not data_path.exists():
        raise RuntimeError(f"Data not found at {data_path}")

    print(f"Data path: {data_path}")

    # Dataset
    dataset = Stage0Dataset(data_root=str(data_path), image_size=image_size)

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True, persistent_workers=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = Stage0NetSimple(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    scaler = torch.amp.GradScaler('cuda')

    print("✓ Using SIMPLE affine model (better gradients)")

    # Directories
    model_dir = script_dir / 'models'
    model_dir.mkdir(exist_ok=True)
    debug_dir = script_dir / 'debug_outputs_simple'
    debug_dir.mkdir(exist_ok=True)

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, scaler)

        should_visualize = (epoch == 1 or epoch % 5 == 0)
        if should_visualize:
            val_loss, val_samples = validate(model, val_loader, device, return_samples=True)
        else:
            val_loss = validate(model, val_loader, device, return_samples=False)
            val_samples = None

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Visualize
        if should_visualize and val_samples is not None:
            print(f"Saving visualizations...")
            for i in range(min(3, val_samples['distorted'].shape[0])):
                viz_path = debug_dir / f'epoch{epoch:03d}_sample{i}.png'
                visualize_affine_predictions(
                    val_samples['distorted'][i],
                    val_samples['clean'][i],
                    val_samples['warped'][i],
                    val_samples['theta'][i],
                    viz_path
                )
            print(f"✓ Saved to {debug_dir}")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = model_dir / 'stage0_simple_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, str(save_path))
            print(f"✓ Saved best model to {save_path}")

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
