#!/usr/bin/env python3
"""
Stage 0: Supervised Homography Prediction (NORMALIZED)

Train a network to predict homography matrices from distorted images alone,
using ground truth homographies from feature matching as supervision.

KEY FIX: Work in normalized [0,1] coordinate space to avoid huge loss values!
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
import pickle
import matplotlib.pyplot as plt


def normalize_homography(H_pixel, src_w, src_h, dst_w, dst_h):
    """
    Convert homography from pixel coordinates to normalized [0,1] coordinates.

    This prevents huge loss values from pixel-space translations!
    """
    # Scale matrices
    S_src = np.array([[src_w, 0, 0],
                      [0, src_h, 0],
                      [0, 0, 1]], dtype=np.float32)

    S_dst_inv = np.array([[1.0/dst_w, 0, 0],
                          [0, 1.0/dst_h, 0],
                          [0, 0, 1]], dtype=np.float32)

    # Convert: H_normalized = S_dst_inv @ H_pixel @ S_src
    H_norm = S_dst_inv @ H_pixel @ S_src

    # Normalize so H[2,2] = 1
    H_norm = H_norm / H_norm[2, 2]

    return H_norm


class HomographyDataset(Dataset):
    """Dataset with normalized homographies."""

    def __init__(self, data_root='data/train', labels_file='data/homography_labels.pkl',
                 image_size=(544, 424)):
        self.data_root = Path(data_root)
        self.image_size = image_size

        # Load labels
        with open(labels_file, 'rb') as f:
            self.homography_labels = pickle.load(f)

        print(f"Loaded {len(self.homography_labels)} homography labels")

        # Build samples (don't load images yet - too slow!)
        self.samples = []
        for key, label in self.homography_labels.items():
            patient_id = label['patient_id']
            suffix = label['suffix']
            distorted_path = self.data_root / patient_id / f'{patient_id}-{suffix}.png'
            clean_path = self.data_root / patient_id / f'{patient_id}-0001.png'

            if distorted_path.exists() and clean_path.exists():
                self.samples.append({
                    'path': distorted_path,
                    'clean_path': clean_path,
                    'homography_pixel': label['homography'],
                    'patient_id': patient_id,
                    'suffix': suffix,
                    'inlier_ratio': label['stats']['inlier_ratio']
                })

        print(f"Found {len(self.samples)} valid samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load distorted image
        img = cv2.imread(str(sample['path']))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Get original size (before resize)
        distorted_h, distorted_w = img.shape[:2]

        # Load clean image to get its size
        clean_img = cv2.imread(str(sample['clean_path']))
        clean_h, clean_w = clean_img.shape[:2]

        # Resize
        img = cv2.resize(img, self.image_size, interpolation=cv2.INTER_AREA)

        # Normalize to [0, 1]
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        # Normalize homography to [0,1] coordinate space
        # IMPORTANT: Use correct dimensions for source (distorted) and dest (clean)!
        H_pixel = sample['homography_pixel']
        H_norm = normalize_homography(H_pixel, distorted_w, distorted_h, clean_w, clean_h)
        H = torch.from_numpy(H_norm).float()

        return {
            'image': img_tensor,
            'homography': H,
            'inlier_ratio': sample['inlier_ratio']
        }


class HomographyNet(nn.Module):
    """Network that predicts normalized 3x3 homography matrix."""

    def __init__(self, pretrained=True):
        super().__init__()

        # ResNet18 backbone
        resnet = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Predict 9 values for 3x3 homography
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 9)
        )

        # Initialize to identity: [1,0,0, 0,1,0, 0,0,1]
        with torch.no_grad():
            self.fc[-1].weight.data.zero_()
            self.fc[-1].weight.data *= 0.01  # Small weights
            self.fc[-1].bias.data.copy_(torch.tensor([1,0,0, 0,1,0, 0,0,1], dtype=torch.float32))

    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        h_flat = self.fc(features)
        H = h_flat.view(-1, 3, 3)
        return H


def train_epoch(model, dataloader, optimizer, device, epoch, scaler):
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc=f'Epoch {epoch}')

    for batch in progress:
        images = batch['image'].to(device)
        H_target = batch['homography'].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast('cuda'):
            H_pred = model(images)

            # MSE loss on normalized homography
            loss = F.mse_loss(H_pred, H_target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        progress.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for batch in dataloader:
                images = batch['image'].to(device)
                H_target = batch['homography'].to(device)

                H_pred = model(images)
                loss = F.mse_loss(H_pred, H_target)
                total_loss += loss.item()

    return total_loss / len(dataloader)


def visualize_predictions(model, dataset, device, save_dir, epoch, num_samples=3):
    """Visualize predictions with actual warped images."""
    model.eval()
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    with torch.no_grad():
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            image = sample['image'].unsqueeze(0).to(device)
            H_target = sample['homography']

            H_pred = model(image).squeeze(0).cpu()

            # Convert image to numpy for warping (HxWxC, uint8)
            img_np = (sample['image'].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            h, w = img_np.shape[:2]

            # Denormalize homographies to pixel space
            def denormalize_H(H_norm, width, height):
                S = np.array([[width, 0, 0],
                              [0, height, 0],
                              [0, 0, 1]], dtype=np.float32)
                S_inv = np.array([[1.0/width, 0, 0],
                                  [0, 1.0/height, 0],
                                  [0, 0, 1]], dtype=np.float32)
                H_pixel = S @ H_norm @ S_inv
                return H_pixel / H_pixel[2, 2]

            H_target_pixel = denormalize_H(H_target.numpy(), w, h)
            H_pred_pixel = denormalize_H(H_pred.numpy(), w, h)

            # Warp images
            warped_target = cv2.warpPerspective(img_np, H_target_pixel, (w, h))
            warped_pred = cv2.warpPerspective(img_np, H_pred_pixel, (w, h))

            fig, axes = plt.subplots(2, 3, figsize=(18, 12))

            # Row 1: Original and warped results
            ax = axes[0, 0]
            ax.imshow(img_np)
            ax.set_title('Original Distorted', fontsize=14, fontweight='bold')
            ax.axis('off')

            ax = axes[0, 1]
            ax.imshow(warped_target)
            ax.set_title('Warped (Target H)', fontsize=14, fontweight='bold')
            ax.axis('off')

            ax = axes[0, 2]
            ax.imshow(warped_pred)
            ax.set_title('Warped (Predicted H)', fontsize=14, fontweight='bold')
            ax.axis('off')

            # Row 2: Homography matrices and difference
            ax = axes[1, 0]
            ax.axis('off')
            ax.set_title('Target H (Normalized)', fontsize=12, fontweight='bold')
            text = f"{H_target.numpy()}\n\nInlier: {sample['inlier_ratio']:.3f}"
            ax.text(0.1, 0.5, text, fontsize=8, family='monospace',
                   verticalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

            ax = axes[1, 1]
            ax.axis('off')
            ax.set_title('Predicted H (Normalized)', fontsize=12, fontweight='bold')
            diff = torch.abs(H_pred - H_target).mean().item()
            text = f"{H_pred.numpy()}\n\nMAE: {diff:.4f}"
            ax.text(0.1, 0.5, text, fontsize=8, family='monospace',
                   verticalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

            # Difference between warped images
            ax = axes[1, 2]
            diff_img = np.abs(warped_pred.astype(float) - warped_target.astype(float)).mean(axis=2)
            im = ax.imshow(diff_img, cmap='hot', vmin=0, vmax=50)
            ax.set_title(f'Warp Difference (Mean: {diff_img.mean():.2f})', fontsize=12, fontweight='bold')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)

            plt.tight_layout()
            plt.savefig(save_dir / f'epoch{epoch:03d}_sample{i}.png', dpi=100, bbox_inches='tight')
            plt.close()

    print(f"✓ Saved visualizations")


def main():
    batch_size = 32
    num_epochs = 50
    learning_rate = 1e-4
    image_size = (544, 424)
    num_workers = 4

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    dataset = HomographyDataset(
        data_root='data/train',
        labels_file='data/homography_labels.pkl',
        image_size=image_size
    )

    # Split
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True, persistent_workers=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Model
    model = HomographyNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    scaler = torch.amp.GradScaler('cuda')

    print("✓ Training with NORMALIZED supervised homographies")

    # Directories
    model_dir = Path('models/models')
    model_dir.mkdir(exist_ok=True, parents=True)
    debug_dir = Path('models/debug_outputs_supervised')
    debug_dir.mkdir(exist_ok=True)

    best_val_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, device, epoch, scaler)
        val_loss = validate(model, val_loader, device)

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Visualize
        if epoch == 1 or epoch % 5 == 0:
            visualize_predictions(model, val_dataset.dataset, device, debug_dir, epoch)

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = model_dir / 'stage0_supervised_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, str(save_path))
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")

        # Checkpoint
        if epoch % 10 == 0:
            save_path = model_dir / f'stage0_supervised_epoch{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, str(save_path))

    print("\nTraining complete!")


if __name__ == '__main__':
    main()
