#!/usr/bin/env python3
"""
Verify that ground truth homographies from ORB+RANSAC actually work correctly.
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pickle
from pathlib import Path
import matplotlib.pyplot as plt


def main():
    # Load labels
    with open('data/homography_labels.pkl', 'rb') as f:
        labels = pickle.load(f)

    # Test on first label
    key = list(labels.keys())[0]
    label = labels[key]

    patient_id = label['patient_id']
    suffix = label['suffix']
    H_gt = label['homography']

    print(f"Testing: {patient_id}-{suffix}")
    print(f"Ground truth H:\n{H_gt}")
    print(f"Inlier ratio: {label['stats']['inlier_ratio']:.3f}")

    # Load images
    data_root = Path('data/train')
    distorted_path = data_root / patient_id / f'{patient_id}-{suffix}.png'
    clean_path = data_root / patient_id / f'{patient_id}-0001.png'

    distorted = cv2.imread(str(distorted_path))
    clean = cv2.imread(str(clean_path))

    distorted_rgb = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)
    clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

    print(f"Distorted shape: {distorted.shape}")
    print(f"Clean shape: {clean.shape}")

    # Warp using ground truth H
    h, w = clean.shape[:2]
    warped = cv2.warpPerspective(distorted, H_gt, (w, h))
    warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

    # Compute difference
    diff = np.abs(warped.astype(float) - clean.astype(float)).mean(axis=2)
    print(f"Difference: mean={diff.mean():.2f}, max={diff.max():.2f}")

    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(16, 16))

    axes[0, 0].imshow(distorted_rgb)
    axes[0, 0].set_title('Distorted', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(warped_rgb)
    axes[0, 1].set_title('Warped (Ground Truth H)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    axes[1, 0].imshow(clean_rgb)
    axes[1, 0].set_title('Clean Target', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(diff, cmap='hot', vmin=0, vmax=50)
    axes[1, 1].set_title(f'Difference (Mean: {diff.mean():.2f})', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig('models/verify_ground_truth.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: models/verify_ground_truth.png")
    plt.close()


if __name__ == '__main__':
    main()
