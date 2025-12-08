#!/usr/bin/env python3
"""
Complete Stage 0 + Stage 1 Pipeline (Robust Version)

Uses improved grid detection with:
- Morphological filtering to isolate grid from ECG traces
- Hough transform for robust line detection
- Outlier displacement filtering
- Adaptive smoothing
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path
import matplotlib.pyplot as plt
from grid_rectification_robust import apply_grid_rectification


class HomographyNet(nn.Module):
    """Stage 0: Network that predicts normalized 3x3 homography matrix."""

    def __init__(self, pretrained=False):
        super().__init__()

        resnet = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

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
    """Convert normalized homography back to pixel coordinates."""
    S_dst = np.array([[dst_w, 0, 0],
                      [0, dst_h, 0],
                      [0, 0, 1]], dtype=np.float32)

    S_src_inv = np.array([[1.0/src_w, 0, 0],
                          [0, 1.0/src_h, 0],
                          [0, 0, 1]], dtype=np.float32)

    H_pixel = S_dst @ H_norm @ S_src_inv
    return H_pixel / H_pixel[2, 2]


def stage0_homography_correction(model, distorted_img, clean_ref_shape, device, image_size=(544, 424)):
    """Stage 0: Apply homography correction."""
    print("Stage 0: Homography correction...")

    distorted_h, distorted_w = distorted_img.shape[:2]
    clean_h, clean_w = clean_ref_shape

    # Resize for model
    img_resized = cv2.resize(distorted_img, image_size, interpolation=cv2.INTER_AREA)
    img_tensor = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0

    # Predict homography
    model.eval()
    with torch.no_grad():
        img_batch = img_tensor.unsqueeze(0).to(device)
        H_norm = model(img_batch).squeeze(0).cpu().numpy()

    # Denormalize
    H_pixel = denormalize_homography(H_norm, distorted_w, distorted_h, clean_w, clean_h)

    # Warp image
    warped = cv2.warpPerspective(distorted_img, H_pixel, (clean_w, clean_h))

    print(f"  ✓ Stage 0 complete")

    return warped, H_pixel


def visualize_comparison(stage0_output, stage1_output, clean_target, suffix, save_path):
    """Compare Stage 0 vs Stage 1 vs Clean with detailed metrics."""

    fig, axes = plt.subplots(2, 3, figsize=(24, 16))

    # Row 1: Full images
    ax = axes[0, 0]
    ax.imshow(stage0_output)
    ax.set_title('Stage 0: After Homography', fontsize=14, fontweight='bold')
    ax.axis('off')

    ax = axes[0, 1]
    ax.imshow(stage1_output)
    ax.set_title('Stage 1: After Grid Rectification (Robust)', fontsize=14, fontweight='bold')
    ax.axis('off')

    ax = axes[0, 2]
    ax.imshow(clean_target)
    ax.set_title('Target: Clean Reference', fontsize=14, fontweight='bold')
    ax.axis('off')

    # Row 2: Difference maps
    diff_stage0 = np.abs(stage0_output.astype(float) - clean_target.astype(float)).mean(axis=2)
    diff_stage1 = np.abs(stage1_output.astype(float) - clean_target.astype(float)).mean(axis=2)

    ax = axes[1, 0]
    im = ax.imshow(diff_stage0, cmap='hot', vmin=0, vmax=50)
    ax.set_title(f'Diff vs Clean (Mean: {diff_stage0.mean():.2f})', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1, 1]
    im = ax.imshow(diff_stage1, cmap='hot', vmin=0, vmax=50)
    ax.set_title(f'Diff vs Clean (Mean: {diff_stage1.mean():.2f})', fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Difference improvement
    improvement = diff_stage0 - diff_stage1
    ax = axes[1, 2]
    im = ax.imshow(improvement, cmap='RdYlGn', vmin=-20, vmax=20)
    improvement_mean = improvement.mean()
    improvement_text = f'Improvement: {improvement_mean:+.2f}\n'
    improvement_text += 'Green=Better, Red=Worse'

    if improvement_mean > 0:
        improvement_text = '✓ ' + improvement_text
    else:
        improvement_text = '✗ ' + improvement_text

    ax.set_title(improvement_text, fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved comparison: {save_path}")
    plt.close()

    return diff_stage0.mean(), diff_stage1.mean(), improvement_mean


def main():
    # Configuration
    model_path = 'models/models/stage0_supervised_best.pth'
    data_root = Path('data/train')
    output_dir = Path('models/stage01_robust_results')
    output_dir.mkdir(exist_ok=True, parents=True)

    image_size = (544, 424)

    # Test on different distortion types
    suffixes = ['0003', '0004', '0006']  # Easy, medium, hard
    num_samples = 3

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    # Load Stage 0 model
    print(f"Loading Stage 0 model from: {model_path}")
    model = HomographyNet(pretrained=False).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"  ✓ Loaded model from epoch {checkpoint['epoch']} (val_loss: {checkpoint['val_loss']:.4f})\n")

    # Track results
    results_summary = {}

    # Collect samples
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    for suffix in suffixes:
        print(f"{'='*80}")
        print(f"Processing -{suffix} images")
        print(f"{'='*80}\n")

        suffix_results = []
        count = 0

        for patient_dir in patient_dirs:
            if count >= num_samples:
                break

            patient_id = patient_dir.name
            distorted_path = patient_dir / f'{patient_id}-{suffix}.png'
            clean_path = patient_dir / f'{patient_id}-0001.png'

            if not distorted_path.exists() or not clean_path.exists():
                continue

            print(f"[{count+1}/{num_samples}] Patient: {patient_id}")

            # Load images
            distorted = cv2.imread(str(distorted_path))
            distorted_rgb = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)

            clean = cv2.imread(str(clean_path))
            clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

            # Stage 0: Homography correction
            stage0_output, H = stage0_homography_correction(
                model, distorted_rgb, clean_rgb.shape[:2], device, image_size
            )

            # Stage 1: Robust grid rectification
            print("\nStage 1: Robust grid rectification...")
            grid_vis_path = output_dir / f'{patient_id}_{suffix}_grid_robust.png'

            stage1_output, src_pts, dst_pts = apply_grid_rectification(
                stage0_output,
                visualize=True,
                vis_path=grid_vis_path,
                smoothing=20.0  # Increased smoothing
            )

            # Visualize comparison
            comparison_path = output_dir / f'{patient_id}_{suffix}_comparison.png'
            diff0, diff1, improvement = visualize_comparison(
                stage0_output, stage1_output, clean_rgb, suffix, comparison_path
            )

            # Save rectified output
            rectified_path = output_dir / f'{patient_id}_{suffix}_rectified.png'
            cv2.imwrite(str(rectified_path), cv2.cvtColor(stage1_output, cv2.COLOR_RGB2BGR))

            print(f"\nResults:")
            print(f"  Stage 0 diff: {diff0:.2f}")
            print(f"  Stage 1 diff: {diff1:.2f}")
            print(f"  Improvement: {improvement:+.2f} {'✓' if improvement > 0 else '✗'}")
            print(f"  ✓ Saved to: {rectified_path}\n")

            suffix_results.append({
                'patient_id': patient_id,
                'diff_stage0': diff0,
                'diff_stage1': diff1,
                'improvement': improvement
            })

            count += 1

        # Summary for this suffix
        if suffix_results:
            improvements = [r['improvement'] for r in suffix_results]
            results_summary[suffix] = {
                'mean_improvement': np.mean(improvements),
                'num_better': sum(1 for i in improvements if i > 0),
                'num_worse': sum(1 for i in improvements if i < 0),
                'results': suffix_results
            }

    # Print overall summary
    print(f"\n{'='*80}")
    print(f"OVERALL SUMMARY - Robust Grid Rectification")
    print(f"{'='*80}\n")

    for suffix, stats in results_summary.items():
        print(f"Suffix -{suffix}:")
        print(f"  Mean improvement: {stats['mean_improvement']:+.2f}")
        print(f"  Better: {stats['num_better']}/{num_samples}")
        print(f"  Worse: {stats['num_worse']}/{num_samples}")
        print()

    print(f"{'='*80}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
