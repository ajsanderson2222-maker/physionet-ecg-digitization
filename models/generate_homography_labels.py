#!/usr/bin/env python3
"""
Generate ground truth homography matrices for all training pairs
using ORB feature matching + RANSAC.

This creates supervised training labels for the neural network.
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
from pathlib import Path
import pickle
from tqdm import tqdm


def compute_homography_orb(distorted, clean):
    """
    Compute homography from distorted to clean using ORB + RANSAC.

    Returns:
        H: 3x3 homography matrix (or None if failed)
        stats: dict with matching statistics
    """
    # Convert to grayscale
    gray_dist = cv2.cvtColor(distorted, cv2.COLOR_BGR2GRAY)
    gray_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)

    # ORB detector
    orb = cv2.ORB_create(nfeatures=5000)

    # Detect and compute
    kp1, des1 = orb.detectAndCompute(gray_dist, None)
    kp2, des2 = orb.detectAndCompute(gray_clean, None)

    if len(kp1) < 4 or len(kp2) < 4:
        return None, {'error': 'not_enough_keypoints'}

    # Match features
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    if len(matches) < 4:
        return None, {'error': 'not_enough_matches'}

    # Extract coordinates
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # Compute homography with RANSAC
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        return None, {'error': 'homography_failed'}

    inliers = mask.ravel().sum()

    stats = {
        'num_keypoints_dist': len(kp1),
        'num_keypoints_clean': len(kp2),
        'num_matches': len(matches),
        'num_inliers': inliers,
        'inlier_ratio': inliers / len(matches)
    }

    return H, stats


def main():
    """Process all training pairs and save homography labels."""

    data_root = Path('data/train')
    output_file = Path('data/homography_labels.pkl')

    # Distorted image suffixes
    distorted_suffixes = ['0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

    # Collect all patient directories
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    print(f"Found {len(patient_dirs)} patient directories")

    # Store homography labels
    homography_labels = {}
    failed_cases = []

    # Process each patient
    for patient_dir in tqdm(patient_dirs, desc="Processing patients"):
        patient_id = patient_dir.name
        clean_path = patient_dir / f'{patient_id}-0001.png'

        if not clean_path.exists():
            continue

        # Load clean image (reference)
        clean = cv2.imread(str(clean_path))

        # Process each distorted version
        for suffix in distorted_suffixes:
            distorted_path = patient_dir / f'{patient_id}-{suffix}.png'

            if not distorted_path.exists():
                continue

            # Load distorted image
            distorted = cv2.imread(str(distorted_path))

            # Compute homography
            H, stats = compute_homography_orb(distorted, clean)

            if H is None:
                failed_cases.append({
                    'patient_id': patient_id,
                    'suffix': suffix,
                    'error': stats.get('error', 'unknown')
                })
                continue

            # Store label
            key = f"{patient_id}-{suffix}"
            homography_labels[key] = {
                'patient_id': patient_id,
                'suffix': suffix,
                'homography': H,
                'stats': stats
            }

    print(f"\n{'='*70}")
    print(f"Successfully processed: {len(homography_labels)} pairs")
    print(f"Failed: {len(failed_cases)} pairs")

    if len(failed_cases) > 0:
        print(f"\nFailed cases:")
        for case in failed_cases[:10]:  # Show first 10
            print(f"  {case['patient_id']}-{case['suffix']}: {case['error']}")
        if len(failed_cases) > 10:
            print(f"  ... and {len(failed_cases) - 10} more")

    # Show statistics
    if len(homography_labels) > 0:
        inlier_ratios = [label['stats']['inlier_ratio'] for label in homography_labels.values()]
        print(f"\nInlier ratio statistics:")
        print(f"  Mean: {np.mean(inlier_ratios):.3f}")
        print(f"  Min: {np.min(inlier_ratios):.3f}")
        print(f"  Max: {np.max(inlier_ratios):.3f}")

    # Save to file
    with open(output_file, 'wb') as f:
        pickle.dump(homography_labels, f)

    print(f"\n✓ Saved homography labels to: {output_file}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
