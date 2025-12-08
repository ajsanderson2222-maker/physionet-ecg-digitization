#!/usr/bin/env python3
"""
Visualize Stage 2 U-Net predictions vs ground truth.
"""

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from stage2_dataset import ECGSegmentationDataset
from stage2_unet import ECGTraceUNet

def visualize_predictions(model, dataset, device, num_samples=6):
    """
    Visualize model predictions vs ground truth.

    Args:
        model: Trained U-Net model
        dataset: ECGSegmentationDataset
        device: torch device
        num_samples: Number of samples to visualize
    """
    model.eval()

    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))

    with torch.no_grad():
        for i in range(num_samples):
            # Get sample
            sample = dataset[i]
            image = sample['image'].unsqueeze(0).to(device)  # [1, 3, H, W]
            mask_gt = sample['mask'].squeeze().cpu().numpy()  # [H, W]
            patient_id = sample['patient_id']

            # Predict
            mask_pred = model(image).squeeze().cpu().numpy()  # [H, W]
            mask_pred_binary = (mask_pred > 0.5).astype(np.uint8)

            # Denormalize image for display
            img_display = image.squeeze().cpu().permute(1, 2, 0).numpy()
            # Denormalize from ImageNet stats
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_display = std * img_display + mean
            img_display = np.clip(img_display, 0, 1)

            # Plot original image
            axes[i, 0].imshow(img_display)
            axes[i, 0].set_title(f'{patient_id}\nOriginal Image')
            axes[i, 0].axis('off')

            # Plot ground truth mask
            axes[i, 1].imshow(mask_gt, cmap='gray')
            axes[i, 1].set_title(f'Ground Truth\nCoverage: {mask_gt.mean()*100:.2f}%')
            axes[i, 1].axis('off')

            # Plot predicted mask (probability)
            axes[i, 2].imshow(mask_pred, cmap='hot', vmin=0, vmax=1)
            axes[i, 2].set_title(f'Prediction (prob)\nCoverage: {mask_pred_binary.mean()*100:.2f}%')
            axes[i, 2].axis('off')

            # Plot overlay (GT=green, Pred=red, Both=yellow)
            overlay = np.zeros((*mask_gt.shape, 3))
            overlay[mask_gt > 0.5] = [0, 1, 0]  # GT in green
            overlay[mask_pred_binary > 0.5] = [1, 0, 0]  # Pred in red
            overlap = (mask_gt > 0.5) & (mask_pred_binary > 0.5)
            overlay[overlap] = [1, 1, 0]  # Overlap in yellow

            axes[i, 3].imshow(overlay)
            axes[i, 3].set_title(f'Overlay\nGT=Green, Pred=Red, Both=Yellow')
            axes[i, 3].axis('off')

    plt.tight_layout()

    # Save figure
    output_path = Path('models/stage2_predictions.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved visualization to: {output_path}")

    plt.show()


def main():
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load validation dataset
    val_dataset = ECGSegmentationDataset(
        data_root='data/train',
        mask_dir='data/stage2_masks',
        image_size=(512, 512),
        use_clean_images=True,
        augment=False,
        split='val',
        train_ratio=0.9
    )

    print(f"Validation dataset size: {len(val_dataset)}\n")

    # Load trained model
    checkpoint_path = Path('models/models/stage2_unet_best.pth')
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    print(f"Loading model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = ECGTraceUNet(in_channels=3, out_channels=1, base_filters=32).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"  Val Dice: {checkpoint['val_dice']:.4f}\n")

    # Visualize predictions
    print("Generating visualizations...")
    visualize_predictions(model, val_dataset, device, num_samples=6)


if __name__ == '__main__':
    main()
