#!/usr/bin/env python3
"""
Stage 0: Rotation/Perspective Correction Network (OPTIMIZED FOR SPEED)

Optimizations:
- Mixed precision (FP16) training
- Lighter model (ResNet18 instead of ResNet34)
- Proper aspect ratio (544x424 = 1.283:1, matching winner's output)
- Larger batch size
- Gradient accumulation
- torch.compile (if available)

Image size: 544x424 is exactly 1/4 of winner's 2176x1696 output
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
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class Stage0Dataset(Dataset):
    """
    Dataset of distorted ECG images with clean references.

    Each sample:
        - distorted: One of -0003, -0004, -0005, -0006, -0009, -0010, -0011, -0012
        - clean: Corresponding -0001 image
    """

    def __init__(self, data_root='data/train', image_size=(544, 424), use_cache=True):
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.distorted_suffixes = ['0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

        # Check if cached version exists
        if use_cache:
            cached_root = Path(str(data_root) + f'_cached_{image_size[0]}x{image_size[1]}')
            if cached_root.exists():
                self.data_root = cached_root
                self.use_cached = True
                print(f"✓ Using cached images from {cached_root}")
            else:
                self.use_cached = False
                print(f"⚠ Cached images not found, using original images")
                print(f"  Run: python preprocess_cache_images.py")
        else:
            self.use_cached = False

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

        # Resize to training size (skip if already cached at correct size)
        if self.use_cached:
            # Images already at correct size, just use them
            distorted_resized = distorted
            clean_resized = clean
        else:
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


class Stage0NetFast(nn.Module):
    """
    Lightweight network that predicts 4 corner keypoints for homography transformation.

    Architecture:
        - ResNet18 backbone (lighter than ResNet34)
        - Global Average Pool
        - FC layers to predict 8 values (4 corners: x1,y1,x2,y2,x3,y3,x4,y4)
    """

    def __init__(self, pretrained=True):
        super().__init__()

        # ResNet18 backbone (lighter and faster)
        resnet = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Predict 8 values: 4 corners (x, y) normalized to [0, 1]
        # ResNet18 has 512 features (vs 512 in ResNet34)
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 8),
            nn.Sigmoid()  # Output in [0, 1]
        )

        # CRITICAL FIX: Initialize to predict corners in correct quadrants
        # We need to ensure corners stay in their quadrants:
        # TL (x<0.5, y<0.5), TR (x>0.5, y<0.5), BR (x>0.5, y>0.5), BL (x<0.5, y>0.5)
        with torch.no_grad():
            last_linear = self.fc[-2]  # The Linear layer before Sigmoid

            # Target keypoints well within their correct quadrants
            # Format: [x1,y1, x2,y2, x3,y3, x4,y4] for TL, TR, BR, BL
            target_kp = torch.tensor([
                0.25, 0.25,   # Top-left (middle of top-left quadrant)
                0.75, 0.25,   # Top-right (middle of top-right quadrant)
                0.75, 0.75,   # Bottom-right (middle of bottom-right quadrant)
                0.25, 0.75    # Bottom-left (middle of bottom-left quadrant)
            ])

            # Convert target sigmoid outputs to logits: logit(p) = log(p/(1-p))
            epsilon = 1e-6
            target_kp = torch.clamp(target_kp, epsilon, 1 - epsilon)
            target_logits = torch.log(target_kp / (1 - target_kp))

            # Set bias to these logits (assuming input features are ~0 initially)
            last_linear.bias.data = target_logits

            # Reduce initial weight magnitude to make training more stable
            last_linear.weight.data *= 0.05  # Even smaller to allow gradients to dominate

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
    try:
        U, S, Vh = torch.linalg.svd(A)
        h = Vh[-1, :]  # Last row of V (or last column of V^T)
        H = h.reshape(3, 3)
    except:
        # If SVD fails, return identity
        H = torch.eye(3, device=src_pts.device, dtype=src_pts.dtype)

    return H


def apply_homography_batch(images, keypoints):
    """
    Apply homography transformation to batch of images (differentiable).

    Args:
        images: (B, 3, H, W) tensor
        keypoints: (B, 8) normalized corner coordinates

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


def visualize_predictions(distorted_img, clean_img, warped_img, keypoints, save_path):
    """
    Visualize predictions: distorted with keypoints, warped, clean, and difference.

    Args:
        distorted_img: (3, H, W) tensor in [0, 1]
        clean_img: (3, H, W) tensor in [0, 1]
        warped_img: (3, H, W) tensor in [0, 1]
        keypoints: (8,) tensor with normalized coordinates
        save_path: Path to save visualization
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Convert tensors to numpy for visualization
    distorted_np = distorted_img.detach().cpu().permute(1, 2, 0).numpy()
    clean_np = clean_img.detach().cpu().permute(1, 2, 0).numpy()
    warped_np = warped_img.detach().cpu().permute(1, 2, 0).numpy()
    kp_np = keypoints.detach().cpu().numpy()

    H, W = distorted_np.shape[:2]

    # Convert normalized keypoints to pixel coordinates
    kp_pixels = kp_np.reshape(4, 2) * np.array([W-1, H-1])

    # 1. Distorted with predicted keypoints
    axes[0, 0].imshow(distorted_np)
    axes[0, 0].set_title('Distorted Image + Predicted Keypoints', fontsize=12, fontweight='bold')

    # Draw keypoints and polygon
    colors = ['red', 'lime', 'blue', 'yellow']
    labels = ['TL', 'TR', 'BR', 'BL']
    for i, (pt, color, label) in enumerate(zip(kp_pixels, colors, labels)):
        axes[0, 0].plot(pt[0], pt[1], 'o', color=color, markersize=10, markeredgecolor='black', markeredgewidth=2)
        axes[0, 0].text(pt[0], pt[1]-15, label, color=color, fontsize=12, fontweight='bold',
                       ha='center', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    # Draw polygon
    polygon = plt.Polygon(kp_pixels, fill=False, edgecolor='cyan', linewidth=2)
    axes[0, 0].add_patch(polygon)
    axes[0, 0].axis('off')

    # 2. Warped result
    axes[0, 1].imshow(warped_np)
    axes[0, 1].set_title('Warped Result (Model Output)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')

    # 3. Clean target
    axes[1, 0].imshow(clean_np)
    axes[1, 0].set_title('Clean Target (Ground Truth)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    # 4. Difference map
    diff = np.abs(warped_np - clean_np)
    diff_mean = diff.mean()
    axes[1, 1].imshow(diff, cmap='hot', vmin=0, vmax=0.5)
    axes[1, 1].set_title(f'Absolute Difference (Mean: {diff_mean:.4f})', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    # Add colorbar for difference
    cbar = plt.colorbar(axes[1, 1].images[0], ax=axes[1, 1], fraction=0.046, pad=0.04)
    cbar.set_label('Pixel Difference', rotation=270, labelpad=15)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def analyze_keypoints(keypoints_batch):
    """
    Analyze statistics of predicted keypoints.

    Args:
        keypoints_batch: (B, 8) tensor

    Returns:
        dict with statistics
    """
    kp = keypoints_batch.detach().cpu().numpy()

    stats = {
        'mean': kp.mean(axis=0),
        'std': kp.std(axis=0),
        'min': kp.min(axis=0),
        'max': kp.max(axis=0),
    }

    # Check if all predictions are similar (indicating stuck model)
    variance = kp.var(axis=0).mean()

    return stats, variance


def train_epoch(model, dataloader, optimizer, device, epoch, scaler, accumulation_steps=1):
    model.train()
    total_loss = 0
    progress = tqdm(dataloader, desc=f'Epoch {epoch}')

    optimizer.zero_grad()

    # Collect keypoints for analysis
    all_keypoints = []

    for batch_idx, batch in enumerate(progress):
        distorted = batch['distorted'].to(device)
        clean = batch['clean'].to(device)

        # Mixed precision training
        with torch.amp.autocast('cuda'):
            # Predict keypoints
            keypoints = model(distorted)  # (B, 8)

            # Apply homography
            warped = apply_homography_batch(distorted, keypoints)

            # Reconstruction loss
            recon_loss = F.l1_loss(warped, clean)

            # Diversity loss: encourage keypoints to vary across batch
            # This prevents the network from predicting the same corners for all images
            kp_mean = keypoints.mean(dim=0, keepdim=True)  # (1, 8) - mean prediction
            kp_variance = ((keypoints - kp_mean) ** 2).mean()  # variance across batch
            diversity_loss = torch.exp(-100 * kp_variance)  # penalty for low variance (high when var is low)

            # Quadrant constraint loss: keep corners in their correct quadrants
            # keypoints: (B, 8) = [x1,y1, x2,y2, x3,y3, x4,y4] for [TL, TR, BR, BL]
            kp_reshaped = keypoints.view(-1, 4, 2)  # (B, 4, 2)
            x_coords = kp_reshaped[:, :, 0]  # (B, 4) - all x coordinates
            y_coords = kp_reshaped[:, :, 1]  # (B, 4) - all y coordinates

            # TL and BL should have x < 0.5, TR and BR should have x > 0.5
            # TL and TR should have y < 0.5, BL and BR should have y > 0.5
            quadrant_penalty = (
                F.relu(x_coords[:, 0] - 0.5).mean() +  # TL x should be < 0.5
                F.relu(0.5 - x_coords[:, 1]).mean() +  # TR x should be > 0.5
                F.relu(0.5 - x_coords[:, 2]).mean() +  # BR x should be > 0.5
                F.relu(x_coords[:, 3] - 0.5).mean() +  # BL x should be < 0.5
                F.relu(y_coords[:, 0] - 0.5).mean() +  # TL y should be < 0.5
                F.relu(y_coords[:, 1] - 0.5).mean() +  # TR y should be < 0.5
                F.relu(0.5 - y_coords[:, 2]).mean() +  # BR y should be > 0.5
                F.relu(0.5 - y_coords[:, 3]).mean()   # BL y should be > 0.5
            )

            # Minimum area constraint: prevent degenerate/collapsed corners
            # Compute area of quadrilateral using cross product (shoelace formula)
            # Area = 0.5 * |x1(y2-y4) + x2(y3-y1) + x3(y4-y2) + x4(y1-y3)|
            x1, y1 = kp_reshaped[:, 0, 0], kp_reshaped[:, 0, 1]  # TL
            x2, y2 = kp_reshaped[:, 1, 0], kp_reshaped[:, 1, 1]  # TR
            x3, y3 = kp_reshaped[:, 2, 0], kp_reshaped[:, 2, 1]  # BR
            x4, y4 = kp_reshaped[:, 3, 0], kp_reshaped[:, 3, 1]  # BL

            area = 0.5 * torch.abs(
                x1 * (y2 - y4) + x2 * (y3 - y1) + x3 * (y4 - y2) + x4 * (y1 - y3)
            )

            # Penalize small areas (normalized coords, so max area is 1.0)
            # We want at least 20% of the image area
            min_area = 0.2
            area_penalty = F.relu(min_area - area).mean()

            # Combined loss
            loss = recon_loss + 0.01 * diversity_loss + 0.1 * quadrant_penalty + 1.0 * area_penalty
            loss = loss / accumulation_steps

        # Backward pass with gradient scaling
        scaler.scale(loss).backward()

        # Update weights every accumulation_steps batches
        if (batch_idx + 1) % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        progress.set_postfix({
            'loss': f'{loss.item() * accumulation_steps:.4f}',
            'recon': f'{recon_loss.item():.4f}',
            'area': f'{area_penalty.item():.4f}',
            'quad': f'{quadrant_penalty.item():.4f}'
        })

        # Collect keypoints for first batch only (for analysis)
        if batch_idx == 0:
            all_keypoints.append(keypoints.detach())

    # Concatenate collected keypoints
    if all_keypoints:
        all_keypoints = torch.cat(all_keypoints, dim=0)
    else:
        all_keypoints = None

    return total_loss / len(dataloader), all_keypoints


def validate(model, dataloader, device, return_samples=False):
    model.eval()
    total_loss = 0

    sample_batch = None

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for batch_idx, batch in enumerate(dataloader):
                distorted = batch['distorted'].to(device)
                clean = batch['clean'].to(device)

                keypoints = model(distorted)
                warped = apply_homography_batch(distorted, keypoints)

                # Use same loss as training
                recon_loss = F.l1_loss(warped, clean)

                # Diversity loss
                kp_mean = keypoints.mean(dim=0, keepdim=True)
                kp_variance = ((keypoints - kp_mean) ** 2).mean()
                diversity_loss = torch.exp(-100 * kp_variance)

                # Quadrant constraint loss
                kp_reshaped = keypoints.view(-1, 4, 2)
                x_coords = kp_reshaped[:, :, 0]
                y_coords = kp_reshaped[:, :, 1]
                quadrant_penalty = (
                    F.relu(x_coords[:, 0] - 0.5).mean() +
                    F.relu(0.5 - x_coords[:, 1]).mean() +
                    F.relu(0.5 - x_coords[:, 2]).mean() +
                    F.relu(x_coords[:, 3] - 0.5).mean() +
                    F.relu(y_coords[:, 0] - 0.5).mean() +
                    F.relu(y_coords[:, 1] - 0.5).mean() +
                    F.relu(0.5 - y_coords[:, 2]).mean() +
                    F.relu(0.5 - y_coords[:, 3]).mean()
                )

                # Area constraint
                x1, y1 = kp_reshaped[:, 0, 0], kp_reshaped[:, 0, 1]
                x2, y2 = kp_reshaped[:, 1, 0], kp_reshaped[:, 1, 1]
                x3, y3 = kp_reshaped[:, 2, 0], kp_reshaped[:, 2, 1]
                x4, y4 = kp_reshaped[:, 3, 0], kp_reshaped[:, 3, 1]
                area = 0.5 * torch.abs(
                    x1 * (y2 - y4) + x2 * (y3 - y1) + x3 * (y4 - y2) + x4 * (y1 - y3)
                )
                area_penalty = F.relu(0.2 - area).mean()

                loss = recon_loss + 0.01 * diversity_loss + 0.1 * quadrant_penalty + 1.0 * area_penalty
                total_loss += loss.item()

                # Save first batch for visualization
                if return_samples and batch_idx == 0:
                    sample_batch = {
                        'distorted': distorted,
                        'clean': clean,
                        'warped': warped,
                        'keypoints': keypoints,
                    }

    if return_samples:
        return total_loss / len(dataloader), sample_batch
    else:
        return total_loss / len(dataloader)


def main():
    # Hyperparameters (OPTIMIZED FOR SPEED)
    batch_size = 32  # Reduced from 64 due to larger image size
    num_epochs = 30  # Reduced from 50 for faster testing
    learning_rate = 1e-4  # Increased from 5e-5 to help escape local minimum
    image_size = (544, 424)  # 1/4 of winner's 2176x1696, preserves 1.283:1 aspect ratio
    accumulation_steps = 1  # Can increase to simulate larger batches
    num_workers = 4  # Adjust based on CPU cores

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    # Find data directory (handle running from different locations)
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent
    data_path = repo_root / 'data' / 'train'

    if not data_path.exists():
        raise RuntimeError(f"Data directory not found at {data_path}. Please ensure data is in the correct location.")

    print(f"Data path: {data_path}")

    # Dataset
    dataset = Stage0Dataset(data_root=str(data_path), image_size=image_size)

    # Split into train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True, persistent_workers=True)

    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")
    print(f"Image size: {image_size}, Batch size: {batch_size}")

    # Model (LIGHTER)
    model = Stage0NetFast(pretrained=True).to(device)

    # Try to compile model for extra speed (PyTorch 2.0+)
    try:
        model = torch.compile(model)
        print("✓ Model compiled with torch.compile()")
    except:
        print("⚠ torch.compile() not available, skipping")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)

    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda')
    print("✓ Mixed precision (FP16) enabled")

    # Setup model save directory
    model_dir = script_dir / 'models'
    model_dir.mkdir(exist_ok=True)

    # Setup debug directory
    debug_dir = script_dir / 'debug_outputs'
    debug_dir.mkdir(exist_ok=True)
    print(f"Debug visualizations will be saved to: {debug_dir}")

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")

        train_loss, train_keypoints = train_epoch(model, train_loader, optimizer, device, epoch, scaler, accumulation_steps)

        # Get validation samples for visualization
        should_visualize = (epoch == 1 or epoch % 5 == 0)
        if should_visualize:
            val_loss, val_samples = validate(model, val_loader, device, return_samples=True)
        else:
            val_loss = validate(model, val_loader, device, return_samples=False)
            val_samples = None

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Analyze and print keypoint statistics
        if train_keypoints is not None:
            stats, variance = analyze_keypoints(train_keypoints)
            print(f"\n=== Keypoint Analysis (Epoch {epoch}) ===")
            print(f"Variance across batch: {variance:.6f} {'⚠ Very low - model might be stuck!' if variance < 0.0001 else ''}")
            print(f"Mean keypoints (normalized): {stats['mean']}")
            print(f"Std keypoints: {stats['std']}")
            print(f"Min: {stats['min']}")
            print(f"Max: {stats['max']}")

            # Check for quadrant violations
            kp_array = train_keypoints.cpu().numpy().reshape(-1, 4, 2)
            violations = []
            if (kp_array[:, 0, 0] > 0.5).any(): violations.append("TL x > 0.5")
            if (kp_array[:, 1, 0] < 0.5).any(): violations.append("TR x < 0.5")
            if (kp_array[:, 2, 0] < 0.5).any(): violations.append("BR x < 0.5")
            if (kp_array[:, 3, 0] > 0.5).any(): violations.append("BL x > 0.5")
            if (kp_array[:, 0, 1] > 0.5).any(): violations.append("TL y > 0.5")
            if (kp_array[:, 1, 1] > 0.5).any(): violations.append("TR y > 0.5")
            if (kp_array[:, 2, 1] < 0.5).any(): violations.append("BR y < 0.5")
            if (kp_array[:, 3, 1] < 0.5).any(): violations.append("BL y < 0.5")

            if violations:
                print(f"⚠ Quadrant violations: {', '.join(violations)}")
            else:
                print("✓ All corners in correct quadrants!")

            # Check areas (detect collapsed corners)
            x1, y1 = kp_array[:, 0, 0], kp_array[:, 0, 1]
            x2, y2 = kp_array[:, 1, 0], kp_array[:, 1, 1]
            x3, y3 = kp_array[:, 2, 0], kp_array[:, 2, 1]
            x4, y4 = kp_array[:, 3, 0], kp_array[:, 3, 1]
            areas = 0.5 * np.abs(x1 * (y2 - y4) + x2 * (y3 - y1) + x3 * (y4 - y2) + x4 * (y1 - y3))
            print(f"Corner areas (normalized): mean={areas.mean():.4f}, min={areas.min():.4f}, max={areas.max():.4f}")
            if areas.min() < 0.05:
                print(f"⚠ WARNING: Some corners are collapsed (area < 0.05)!")

            # Convert first sample to pixel coords for easier interpretation
            kp_pixels = stats['mean'].reshape(4, 2) * np.array([image_size[0]-1, image_size[1]-1])
            print(f"\nMean keypoints in pixels (W={image_size[0]}, H={image_size[1]}):")
            corners = ['Top-Left', 'Top-Right', 'Bottom-Right', 'Bottom-Left']
            for i, corner in enumerate(corners):
                print(f"  {corner}: ({kp_pixels[i][0]:.1f}, {kp_pixels[i][1]:.1f})")

        # Save visualizations
        if should_visualize and val_samples is not None:
            print(f"\nSaving debug visualizations...")
            # Save first 3 samples
            num_samples_to_viz = min(3, val_samples['distorted'].shape[0])
            for i in range(num_samples_to_viz):
                viz_path = debug_dir / f'epoch{epoch:03d}_sample{i}.png'
                visualize_predictions(
                    val_samples['distorted'][i],
                    val_samples['clean'][i],
                    val_samples['warped'][i],
                    val_samples['keypoints'][i],
                    viz_path
                )
            print(f"✓ Saved {num_samples_to_viz} visualizations to {debug_dir}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = model_dir / 'stage0_fast_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, str(save_path))
            print(f"✓ Saved best model (val_loss: {val_loss:.4f}) to {save_path}")

        # Save checkpoint every 5 epochs
        if epoch % 5 == 0:
            save_path = model_dir / f'stage0_fast_epoch{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, str(save_path))

    print("\nTraining complete!")
    print(f"Debug visualizations saved to: {debug_dir}")


if __name__ == '__main__':
    main()
