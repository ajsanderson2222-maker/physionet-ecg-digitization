#!/usr/bin/env python3
"""
Stage 0: Rotation/Perspective Correction Network

Training approach:
- Input: Distorted images (-0003, -0004, -0005, -0006, -0009, -0010, -0011, -0012)
- Network predicts: 4 corner keypoints (8 values)
- Apply homography to warp input
- Loss: Reconstruction vs clean reference (-0001)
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
from glob import glob


class Stage0Dataset(Dataset):
    """
    Dataset of distorted ECG images with clean references.

    Each sample:
        - distorted: One of -0003, -0004, -0005, -0006, -0009, -0010, -0011, -0012
        - clean: Corresponding -0001 image
    """

    def __init__(self, data_root='data/train', image_size=(512, 512)):
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.distorted_suffixes = ['0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

        # Collect all training pairs
        self.pairs = []

        for patient_dir in sorted(self.data_root.glob('*')):
            if not patient_dir.is_dir():
                continue

            patient_id = patient_dir.name
            clean_path = patient_dir / f'{patient_id}-0001.png'

            if not clean_path.exists():
                continue

            # Find all distorted versions for this patient
            for suffix in self.distorted_suffixes:
                distorted_path = patient_dir / f'{patient_id}-{suffix}.png'
                if distorted_path.exists():
                    self.pairs.append({
                        'distorted': distorted_path,
                        'clean': clean_path,
                        'patient_id': patient_id,
                        'suffix': suffix
                    })

        print(f"Found {len(self.pairs)} training pairs from {len(set(p['patient_id'] for p in self.pairs))} patients")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]

        # Load images
        distorted = cv2.imread(str(pair['distorted']))
        distorted = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)

        clean = cv2.imread(str(pair['clean']))
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

        # Resize to training size
        distorted_resized = cv2.resize(distorted, self.image_size, interpolation=cv2.INTER_AREA)
        clean_resized = cv2.resize(clean, self.image_size, interpolation=cv2.INTER_AREA)

        # Normalize to [0, 1]
        distorted_tensor = torch.from_numpy(distorted_resized.transpose(2, 0, 1)).float() / 255.0
        clean_tensor = torch.from_numpy(clean_resized.transpose(2, 0, 1)).float() / 255.0

        return {
            'distorted': distorted_tensor,
            'clean': clean_tensor,
            'patient_id': pair['patient_id'],
            'suffix': pair['suffix']
        }


class Stage0Net(nn.Module):
    """
    Network that predicts 4 corner keypoints for homography transformation.

    Architecture:
        - ResNet34 backbone
        - Global Average Pool
        - FC layers to predict 8 values (4 corners: x1,y1,x2,y2,x3,y3,x4,y4)
    """

    def __init__(self, pretrained=True):
        super().__init__()

        # ResNet34 backbone
        resnet = models.resnet34(pretrained=pretrained)
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Predict 8 values: 4 corners (x, y) normalized to [0, 1]
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 8),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, x):
        """
        Args:
            x: (B, 3, H, W) input image
        Returns:
            keypoints: (B, 8) normalized corner coordinates
        """
        features = self.backbone(x)  # (B, 512, 1, 1)
        features = features.view(features.size(0), -1)  # (B, 512)
        keypoints = self.fc(features)  # (B, 8)
        return keypoints


def compute_homography_matrix_torch(src_pts, dst_pts):
    """
    Compute homography matrix H such that dst = H @ src (differentiable).

    Args:
        src_pts: (4, 2) source points
        dst_pts: (4, 2) destination points

    Returns:
        H: (3, 3) homography matrix
    """
    # Build the system of equations: A @ h = 0
    # For each point correspondence (x, y) -> (x', y'):
    # [-x, -y, -1, 0, 0, 0, x*x', y*x', x']
    # [0, 0, 0, -x, -y, -1, x*y', y*y', y']

    A = []
    for i in range(4):
        x, y = src_pts[i]
        xp, yp = dst_pts[i]

        A.append(torch.stack([-x, -y, -torch.ones_like(x),
                              torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x),
                              x*xp, y*xp, xp]))
        A.append(torch.stack([torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x),
                              -x, -y, -torch.ones_like(x),
                              x*yp, y*yp, yp]))

    A = torch.stack(A)  # (8, 9)

    # Solve using SVD: A @ h = 0
    # The solution is the right singular vector corresponding to the smallest singular value
    try:
        U, S, Vh = torch.linalg.svd(A)
        h = Vh[-1, :]  # Last row of V (or last column of V^T)
        H = h.reshape(3, 3)
    except:
        # If SVD fails, return identity
        H = torch.eye(3, device=src_pts.device, dtype=src_pts.dtype)

    return H


def apply_homography_batch(images, keypoints, target_size=(512, 512)):
    """
    Apply homography transformation to batch of images (differentiable).

    Args:
        images: (B, 3, H, W) tensor
        keypoints: (B, 8) normalized corner coordinates
        target_size: output size

    Returns:
        warped: (B, 3, H, W) warped images
    """
    B, C, H, W = images.shape
    device = images.device

    # Define target corners (standard rectangle)
    target_corners = torch.tensor([
        [0, 0],
        [W-1, 0],
        [W-1, H-1],
        [0, H-1]
    ], dtype=torch.float32, device=device)

    warped_batch = []

    for i in range(B):
        # Convert normalized keypoints to pixel coordinates
        kp = keypoints[i].view(4, 2)  # (4, 2)
        src_corners = kp * torch.tensor([W-1, H-1], device=device, dtype=torch.float32)

        # Compute homography matrix (differentiable)
        H_matrix = compute_homography_matrix_torch(src_corners, target_corners)

        # Create sampling grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )
        ones = torch.ones_like(grid_x)
        coords = torch.stack([grid_x, grid_y, ones], dim=-1)  # (H, W, 3)

        # Apply homography: [x', y', w'] = H @ [x, y, 1]
        coords_flat = coords.view(-1, 3)  # (H*W, 3)
        warped_coords = torch.matmul(H_matrix, coords_flat.T).T  # (H*W, 3)

        # Normalize by w
        warped_x = warped_coords[:, 0] / (warped_coords[:, 2] + 1e-8)
        warped_y = warped_coords[:, 1] / (warped_coords[:, 2] + 1e-8)

        # Reshape to grid
        warped_x = warped_x.view(H, W)
        warped_y = warped_y.view(H, W)

        # Normalize to [-1, 1] for grid_sample
        norm_x = 2.0 * warped_x / (W - 1) - 1.0
        norm_y = 2.0 * warped_y / (H - 1) - 1.0

        grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)

        # Sample
        img_input = images[i:i+1]  # (1, 3, H, W)
        warped = F.grid_sample(img_input, grid, align_corners=True, padding_mode='border')

        warped_batch.append(warped)

    return torch.cat(warped_batch, dim=0)


def train_epoch(model, dataloader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc=f'Epoch {epoch}')

    for batch in progress:
        distorted = batch['distorted'].to(device)
        clean = batch['clean'].to(device)

        optimizer.zero_grad()

        # Predict keypoints
        keypoints = model(distorted)  # (B, 8)

        # Apply homography
        warped = apply_homography_batch(distorted, keypoints)

        # Reconstruction loss
        loss = F.l1_loss(warped, clean)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in dataloader:
            distorted = batch['distorted'].to(device)
            clean = batch['clean'].to(device)

            keypoints = model(distorted)
            warped = apply_homography_batch(distorted, keypoints)

            loss = F.l1_loss(warped, clean)
            total_loss += loss.item()

    return total_loss / len(dataloader)


def main():
    # Hyperparameters
    batch_size = 16
    num_epochs = 50
    learning_rate = 1e-4
    image_size = (512, 512)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    dataset = Stage0Dataset(data_root='data/train', image_size=image_size)

    # Split into train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # Model
    model = Stage0Net(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        val_loss = validate(model, val_loader, device)

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, 'models/stage0_best.pth')
            print(f"✓ Saved best model (val_loss: {val_loss:.4f})")

        # Save checkpoint every 10 epochs
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, f'models/stage0_epoch{epoch}.pth')

    print("\nTraining complete!")


if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    main()
