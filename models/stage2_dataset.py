#!/usr/bin/env python3
"""
Stage 2: U-Net Segmentation Dataset

Loads paired ECG images and segmentation masks for training.
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ECGSegmentationDataset(Dataset):
    """
    Dataset for ECG trace segmentation training.

    Returns:
        image: [3, H, W] RGB image tensor (normalized)
        mask: [1, H, W] binary segmentation mask
    """

    def __init__(self, data_root='data/train', mask_dir='data/stage2_masks',
                 image_size=(512, 512), use_clean_images=True,
                 augment=True, split='train', train_ratio=0.9):
        """
        Args:
            data_root: Root directory with patient data
            mask_dir: Directory with generated segmentation masks
            image_size: Target size (height, width) for training
            use_clean_images: If True, use -0001.png (clean), else use -0003+ (distorted)
            augment: Apply data augmentation
            split: 'train' or 'val'
            train_ratio: Ratio of data to use for training
        """
        self.data_root = Path(data_root)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.use_clean_images = use_clean_images
        self.augment = augment and (split == 'train')

        # Collect all patient IDs with valid masks
        self.samples = []
        patient_dirs = sorted([d for d in self.data_root.iterdir() if d.is_dir()])

        for patient_dir in patient_dirs:
            patient_id = patient_dir.name

            # Check if mask exists
            mask_path = self.mask_dir / f'{patient_id}_mask.png'
            if not mask_path.exists():
                continue

            # Get image path
            if use_clean_images:
                image_path = patient_dir / f'{patient_id}-0001.png'
            else:
                # For distorted images, use -0003 as default
                image_path = patient_dir / f'{patient_id}-0003.png'

            if not image_path.exists():
                continue

            self.samples.append({
                'patient_id': patient_id,
                'image_path': str(image_path),
                'mask_path': str(mask_path)
            })

        # Train/val split
        n_train = int(len(self.samples) * train_ratio)
        if split == 'train':
            self.samples = self.samples[:n_train]
        else:
            self.samples = self.samples[n_train:]

        # Data augmentation pipeline
        if self.augment:
            self.transform = A.Compose([
                A.Resize(height=image_size[0], width=image_size[1]),  # Always resize first
                A.RandomResizedCrop(size=image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.5),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.GaussNoise(p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(height=image_size[0], width=image_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

        print(f"Created {split} dataset with {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load image (RGB)
        image = cv2.imread(sample['image_path'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load mask (grayscale, binary)
        mask = cv2.imread(sample['mask_path'], cv2.IMREAD_GRAYSCALE)

        # Ensure mask is binary (0 or 1)
        mask = (mask > 127).astype(np.uint8)

        # Apply augmentation/transforms
        transformed = self.transform(image=image, mask=mask)
        image = transformed['image']  # [3, H, W]
        mask = transformed['mask']    # [H, W]

        # Ensure mask is tensor and add channel dimension
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).float()
        else:
            mask = mask.float()
        mask = mask.unsqueeze(0)  # [1, H, W]

        return {
            'image': image,
            'mask': mask,
            'patient_id': sample['patient_id']
        }


def test_dataset():
    """Test dataset loading."""
    print("Testing ECG Segmentation Dataset...")

    # Create dataset
    dataset = ECGSegmentationDataset(
        data_root='data/train',
        mask_dir='data/stage2_masks',
        image_size=(512, 512),
        use_clean_images=True,
        augment=True,
        split='train'
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test loading a sample
    sample = dataset[0]

    print(f"\nSample 0:")
    print(f"  Patient ID: {sample['patient_id']}")
    print(f"  Image shape: {sample['image'].shape}")
    print(f"  Mask shape: {sample['mask'].shape}")
    print(f"  Image dtype: {sample['image'].dtype}")
    print(f"  Mask dtype: {sample['mask'].dtype}")
    print(f"  Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
    print(f"  Mask range: [{sample['mask'].min():.3f}, {sample['mask'].max():.3f}]")
    print(f"  Mask coverage: {sample['mask'].mean()*100:.2f}%")

    # Test batch loading
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    batch = next(iter(loader))

    print(f"\nBatch test:")
    print(f"  Batch image shape: {batch['image'].shape}")
    print(f"  Batch mask shape: {batch['mask'].shape}")


if __name__ == '__main__':
    test_dataset()
