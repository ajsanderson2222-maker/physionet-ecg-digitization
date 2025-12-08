#!/usr/bin/env python3
"""
Align distorted ECG images to clean reference using feature matching + RANSAC.

This is the classical CV approach used for:
- Panorama stitching
- Image registration
- Augmented reality

It should work well for ECG alignment!
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def align_images_orb(distorted, clean, visualize=False):
    """
    Align distorted image to clean image using ORB feature matching + RANSAC.

    Args:
        distorted: Distorted image (BGR)
        clean: Clean reference image (BGR)
        visualize: If True, return visualization data

    Returns:
        (warped_image, homography_matrix, match_info)
    """
    # Convert to grayscale
    gray_distorted = cv2.cvtColor(distorted, cv2.COLOR_BGR2GRAY)
    gray_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # Create ORB detector
    orb = cv2.ORB_create(nfeatures=5000)  # More features = more robust

    # Detect keypoints and compute descriptors
    print("Detecting ORB features...")
    kp1, des1 = orb.detectAndCompute(gray_distorted, None)
    kp2, des2 = orb.detectAndCompute(gray_clean, None)

    print(f"  Distorted: {len(kp1)} keypoints")
    print(f"  Clean: {len(kp2)} keypoints")

    if len(kp1) < 4 or len(kp2) < 4:
        print("  ✗ Not enough keypoints!")
        return None, None, None

    # Match features using BFMatcher
    print("Matching features...")
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    # Sort by distance (best matches first)
    matches = sorted(matches, key=lambda x: x.distance)

    print(f"  Found {len(matches)} matches")

    if len(matches) < 4:
        print("  ✗ Not enough matches!")
        return None, None, None

    # Extract matched keypoint coordinates
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Find homography using RANSAC
    print("Computing homography with RANSAC...")
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        print("  ✗ Homography computation failed!")
        return None, None, None

    # Count inliers
    inliers = mask.ravel().sum()
    print(f"  Inliers: {inliers}/{len(matches)} ({100*inliers/len(matches):.1f}%)")

    # Warp distorted image
    h, w = clean.shape[:2]
    warped = cv2.warpPerspective(distorted, H, (w, h))

    match_info = {
        'num_keypoints_distorted': len(kp1),
        'num_keypoints_clean': len(kp2),
        'num_matches': len(matches),
        'num_inliers': inliers,
        'inlier_ratio': inliers / len(matches),
        'keypoints_distorted': kp1,
        'keypoints_clean': kp2,
        'matches': matches,
        'mask': mask,
    }

    return warped, H, match_info


def visualize_alignment(distorted, clean, warped, match_info, save_path):
    """
    Visualize the alignment results.
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))

    # 1. Distorted with keypoints
    ax = axes[0, 0]
    distorted_rgb = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)
    ax.imshow(distorted_rgb)
    ax.set_title(f'Distorted + Keypoints ({match_info["num_keypoints_distorted"]})',
                fontweight='bold', fontsize=14)

    # Draw some keypoints (sample to avoid clutter)
    kps = match_info['keypoints_distorted']
    for kp in kps[::max(1, len(kps)//100)]:  # Show ~100 keypoints
        circle = plt.Circle((kp.pt[0], kp.pt[1]), 3, color='lime', fill=False, linewidth=1)
        ax.add_patch(circle)
    ax.axis('off')

    # 2. Clean with keypoints
    ax = axes[0, 1]
    clean_rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    ax.imshow(clean_rgb)
    ax.set_title(f'Clean + Keypoints ({match_info["num_keypoints_clean"]})',
                fontweight='bold', fontsize=14)

    kps = match_info['keypoints_clean']
    for kp in kps[::max(1, len(kps)//100)]:
        circle = plt.Circle((kp.pt[0], kp.pt[1]), 3, color='lime', fill=False, linewidth=1)
        ax.add_patch(circle)
    ax.axis('off')

    # 3. Feature matches (show top 50)
    ax = axes[0, 2]
    gray_distorted = cv2.cvtColor(distorted, cv2.COLOR_BGR2GRAY)
    gray_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # Filter for inlier matches only
    matches = match_info['matches']
    mask = match_info['mask'].ravel()
    good_matches = [m for i, m in enumerate(matches) if mask[i]][:50]  # Top 50 inliers

    match_img = cv2.drawMatches(gray_distorted, match_info['keypoints_distorted'],
                                gray_clean, match_info['keypoints_clean'],
                                good_matches, None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    ax.imshow(match_img, cmap='gray')
    ax.set_title(f'Feature Matches (Top 50 Inliers)', fontweight='bold', fontsize=14)
    ax.axis('off')

    # 4. Warped result
    ax = axes[1, 0]
    warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
    ax.imshow(warped_rgb)
    ax.set_title('Warped Result (Aligned)', fontweight='bold', fontsize=14)
    ax.axis('off')

    # 5. Clean target
    ax = axes[1, 1]
    ax.imshow(clean_rgb)
    ax.set_title('Clean Target', fontweight='bold', fontsize=14)
    ax.axis('off')

    # 6. Difference
    ax = axes[1, 2]
    diff = np.abs(warped.astype(float) - clean.astype(float)).mean(axis=2)
    im = ax.imshow(diff, cmap='hot', vmin=0, vmax=50)
    ax.set_title(f'Difference (Mean: {diff.mean():.2f})', fontweight='bold', fontsize=14)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

    # Add stats
    stats_text = f"""
Alignment Statistics:

Keypoints:
  Distorted: {match_info['num_keypoints_distorted']}
  Clean: {match_info['num_keypoints_clean']}

Matches:
  Total: {match_info['num_matches']}
  Inliers: {match_info['num_inliers']}
  Ratio: {match_info['inlier_ratio']*100:.1f}%

Difference:
  Mean: {diff.mean():.2f}
  Max: {diff.max():.2f}
"""

    fig.text(0.02, 0.02, stats_text, fontsize=10, family='monospace',
            verticalalignment='bottom',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization: {save_path}")
    plt.close()


def main():
    """Test feature matching alignment on distorted ECG images."""
    data_root = Path('data/train')
    output_dir = Path('experiments/feature_matching_results')
    output_dir.mkdir(exist_ok=True)

    # Test on first 3 patients
    test_patients = sorted([d for d in data_root.iterdir() if d.is_dir()])[:3]

    for patient_dir in test_patients:
        patient_id = patient_dir.name

        clean_path = patient_dir / f'{patient_id}-0001.png'
        distorted_path = patient_dir / f'{patient_id}-0003.png'

        if not clean_path.exists() or not distorted_path.exists():
            continue

        print(f"\n{'='*70}")
        print(f"Processing: {patient_id}")
        print(f"{'='*70}")

        # Load images
        distorted = cv2.imread(str(distorted_path))
        clean = cv2.imread(str(clean_path))

        print(f"Image sizes: distorted={distorted.shape[:2]}, clean={clean.shape[:2]}")

        # Align using feature matching
        warped, H, match_info = align_images_orb(distorted, clean, visualize=True)

        if warped is None:
            print(f"✗ Alignment failed for {patient_id}")
            continue

        print(f"\n✓ Alignment successful!")
        print(f"Homography matrix:")
        print(H)

        # Visualize
        output_path = output_dir / f'{patient_id}_alignment.png'
        visualize_alignment(distorted, clean, warped, match_info, output_path)

        # Save warped image
        warped_path = output_dir / f'{patient_id}_warped.png'
        cv2.imwrite(str(warped_path), warped)
        print(f"✓ Saved warped image: {warped_path}")

    print(f"\n{'='*70}")
    print(f"Results saved to: {output_dir}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
