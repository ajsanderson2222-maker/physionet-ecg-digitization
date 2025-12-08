#!/usr/bin/env python3
"""
Inference pipeline for Stage 0 supervised homography model.

Test the trained model on specific distorted images and visualize results.
"""

import sys
sys.path.insert(0, 'src')

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path
import matplotlib.pyplot as plt


class HomographyNet(nn.Module):
    """Network that predicts normalized 3x3 homography matrix."""

    def __init__(self, pretrained=False):
        super().__init__()

        # ResNet18 backbone
        resnet = models.resnet18(weights=None)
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

    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        h_flat = self.fc(features)
        H = h_flat.view(-1, 3, 3)
        return H


def denormalize_homography(H_norm, src_w, src_h, dst_w, dst_h):
    """
    Convert normalized homography back to pixel coordinates.

    Args:
        H_norm: Normalized homography matrix
        src_w, src_h: Source (distorted) image dimensions
        dst_w, dst_h: Destination (clean) image dimensions
    """
    # S_dst scales destination coordinates
    S_dst = np.array([[dst_w, 0, 0],
                      [0, dst_h, 0],
                      [0, 0, 1]], dtype=np.float32)

    # S_src_inv scales source coordinates
    S_src_inv = np.array([[1.0/src_w, 0, 0],
                          [0, 1.0/src_h, 0],
                          [0, 0, 1]], dtype=np.float32)

    # H_pixel = S_dst @ H_norm @ S_src_inv
    H_pixel = S_dst @ H_norm @ S_src_inv
    return H_pixel / H_pixel[2, 2]


def load_and_preprocess_image(image_path, image_size=(544, 424)):
    """Load image and preprocess for model input."""
    # Load image
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Get original size
    orig_h, orig_w = img_rgb.shape[:2]

    # Resize
    img_resized = cv2.resize(img_rgb, image_size, interpolation=cv2.INTER_AREA)

    # Normalize to [0, 1] and convert to tensor
    img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0

    return img_tensor, img_resized, (orig_w, orig_h)


def predict_homography(model, image_tensor, device):
    """Predict homography for a single image."""
    model.eval()
    with torch.no_grad():
        image_batch = image_tensor.unsqueeze(0).to(device)
        H_norm = model(image_batch).squeeze(0).cpu().numpy()
    return H_norm


def visualize_inference_result(distorted, warped, clean, H_pixel, save_path):
    """Visualize inference results with comparison to clean target."""

    fig, axes = plt.subplots(2, 2, figsize=(16, 16))

    # 1. Original Distorted
    ax = axes[0, 0]
    ax.imshow(distorted)
    ax.set_title('Original Distorted Image', fontsize=14, fontweight='bold')
    ax.axis('off')

    # 2. Warped (Predicted)
    ax = axes[0, 1]
    ax.imshow(warped)
    ax.set_title('Warped (Predicted H)', fontsize=14, fontweight='bold')
    ax.axis('off')

    # 3. Clean Target
    ax = axes[1, 0]
    ax.imshow(clean)
    ax.set_title('Clean Target (-0001.png)', fontsize=14, fontweight='bold')
    ax.axis('off')

    # 4. Difference
    ax = axes[1, 1]
    diff = np.abs(warped.astype(float) - clean.astype(float)).mean(axis=2)
    im = ax.imshow(diff, cmap='hot', vmin=0, vmax=50)
    ax.set_title(f'Difference (Mean: {diff.mean():.2f})', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Add homography matrix
    H_text = f"Predicted Homography (Pixel Space):\n\n"
    H_text += f"{H_pixel[0,0]:.4f}  {H_pixel[0,1]:.4f}  {H_pixel[0,2]:.4f}\n"
    H_text += f"{H_pixel[1,0]:.4f}  {H_pixel[1,1]:.4f}  {H_pixel[1,2]:.4f}\n"
    H_text += f"{H_pixel[2,0]:.4f}  {H_pixel[2,1]:.4f}  {H_pixel[2,2]:.4f}\n"
    H_text += f"\nDifference vs Clean:\n"
    H_text += f"  Mean: {diff.mean():.2f}\n"
    H_text += f"  Max: {diff.max():.2f}\n"
    H_text += f"  Min: {diff.min():.2f}"

    fig.text(0.02, 0.02, H_text, fontsize=9, family='monospace',
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {save_path}")
    plt.close()


def main():
    # Configuration
    model_path = 'models/models/stage0_supervised_best.pth'
    data_root = Path('data/train')
    output_dir = Path('models/inference_results')
    output_dir.mkdir(exist_ok=True, parents=True)

    image_size = (544, 424)
    suffix = '0006'  # Test on -0006 images

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from: {model_path}")
    model = HomographyNet(pretrained=False).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  ✓ Loaded model from epoch {checkpoint['epoch']} (val_loss: {checkpoint['val_loss']:.4f})")

    # Find all patients with -0006 images
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    test_patients = []

    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        distorted_path = patient_dir / f'{patient_id}-{suffix}.png'
        clean_path = patient_dir / f'{patient_id}-0001.png'

        if distorted_path.exists() and clean_path.exists():
            test_patients.append(patient_id)

    print(f"\nFound {len(test_patients)} patients with -{suffix}.png images")
    print(f"Testing on first 10 patients...")

    # Process each patient
    for i, patient_id in enumerate(test_patients[:10]):
        print(f"\n[{i+1}/10] Processing: {patient_id}")

        patient_dir = data_root / patient_id
        distorted_path = patient_dir / f'{patient_id}-{suffix}.png'
        clean_path = patient_dir / f'{patient_id}-0001.png'

        # Load ORIGINAL images (not resized) for warping
        distorted_orig = cv2.imread(str(distorted_path))
        distorted_orig_rgb = cv2.cvtColor(distorted_orig, cv2.COLOR_BGR2RGB)
        distorted_h, distorted_w = distorted_orig_rgb.shape[:2]

        clean_orig = cv2.imread(str(clean_path))
        clean_orig_rgb = cv2.cvtColor(clean_orig, cv2.COLOR_BGR2RGB)
        clean_h, clean_w = clean_orig_rgb.shape[:2]

        # Load and preprocess for model
        img_tensor, img_resized, _ = load_and_preprocess_image(distorted_path, image_size)

        # Predict homography
        H_norm = predict_homography(model, img_tensor, device)

        # Denormalize to pixel space using CORRECT dimensions
        # Training normalized using (distorted_w, distorted_h, clean_w, clean_h)
        H_pixel = denormalize_homography(H_norm, distorted_w, distorted_h, clean_w, clean_h)

        # Warp ORIGINAL image (full resolution) to clean size
        warped_orig = cv2.warpPerspective(distorted_orig_rgb, H_pixel, (clean_w, clean_h))

        # Resize warped result for visualization
        warped = cv2.resize(warped_orig, image_size, interpolation=cv2.INTER_AREA)

        # Load clean target (resized to match)
        clean = cv2.imread(str(clean_path))
        clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        clean_resized = cv2.resize(clean_rgb, image_size, interpolation=cv2.INTER_AREA)

        # Visualize
        output_path = output_dir / f'{patient_id}_{suffix}_result.png'
        visualize_inference_result(img_resized, warped, clean_resized, H_pixel, output_path)

        # Print homography
        print(f"  Predicted H (normalized):")
        print(f"    {H_norm}")

        # Compute difference stats
        diff = np.abs(warped.astype(float) - clean_resized.astype(float)).mean(axis=2)
        print(f"  Difference: mean={diff.mean():.2f}, max={diff.max():.2f}")

    print(f"\n{'='*70}")
    print(f"Inference complete! Results saved to: {output_dir}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
