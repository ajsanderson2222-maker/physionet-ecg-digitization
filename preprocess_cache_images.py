#!/usr/bin/env python3
"""
Pre-process and cache all training images at target resolution
This eliminates the data loading bottleneck during training
Uses multiprocessing with 6 workers for speed
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys
from multiprocessing import Pool, cpu_count

def process_single_image(args):
    """Process a single image (called by worker)"""
    img_path, output_path, target_size = args

    try:
        # Skip if already processed
        if output_path.exists():
            return 'skipped'

        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            return f'error: Could not load {img_path}'

        # Resize (using INTER_AREA for downscaling quality)
        img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

        # Save resized image
        cv2.imwrite(str(output_path), img_resized, [cv2.IMWRITE_PNG_COMPRESSION, 3])

        return 'processed'

    except Exception as e:
        return f'error: {e}'

def preprocess_images(data_root='data/train', target_size=(544, 424), output_root=None, num_workers=6):
    """
    Resize all training images to target size and save them

    Args:
        data_root: Source directory with original images
        target_size: (width, height) to resize to
        output_root: Where to save cached images (default: data_root + '_cached_WxH')
        num_workers: Number of parallel workers
    """
    data_root = Path(data_root)

    if output_root is None:
        output_root = Path(str(data_root) + f'_cached_{target_size[0]}x{target_size[1]}')
    else:
        output_root = Path(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Preprocessing images:")
    print(f"  Source:      {data_root}")
    print(f"  Destination: {output_root}")
    print(f"  Target size: {target_size[0]}x{target_size[1]}")
    print(f"  Workers:     {num_workers}")

    # Get all patient directories
    patient_dirs = sorted([d for d in data_root.glob('*') if d.is_dir()])
    print(f"  Found {len(patient_dirs)} patient directories")

    # Suffixes to process
    suffixes = ['0001', '0003', '0004', '0005', '0006', '0009', '0010', '0011', '0012']

    # Build list of all images to process
    tasks = []
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name

        # Create output directory for this patient
        output_patient_dir = output_root / patient_id
        output_patient_dir.mkdir(exist_ok=True)

        for suffix in suffixes:
            img_path = patient_dir / f'{patient_id}-{suffix}.png'
            output_path = output_patient_dir / f'{patient_id}-{suffix}.png'

            if img_path.exists():
                tasks.append((img_path, output_path, target_size))

    print(f"  Total images to process: {len(tasks)}")
    print()

    # Process images in parallel
    processed_images = 0
    skipped_images = 0
    errors = []

    with Pool(processes=num_workers) as pool:
        with tqdm(total=len(tasks), desc="Processing images", unit="img") as pbar:
            for result in pool.imap_unordered(process_single_image, tasks):
                if result == 'processed':
                    processed_images += 1
                elif result == 'skipped':
                    skipped_images += 1
                elif result.startswith('error'):
                    errors.append(result)

                pbar.update(1)
                pbar.set_postfix({'processed': processed_images, 'skipped': skipped_images})

    print()
    print("=" * 70)
    print("Preprocessing complete!")
    print(f"  Processed: {processed_images}")
    print(f"  Skipped:   {skipped_images} (already existed)")
    print(f"  Errors:    {len(errors)}")
    print(f"  Total:     {len(tasks)}")
    print(f"  Output:    {output_root}")
    print("=" * 70)

    if errors:
        print(f"\nErrors encountered:")
        for error in errors[:10]:  # Show first 10 errors
            print(f"  {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")

    # Calculate size savings
    try:
        original_size = sum(f.stat().st_size for f in data_root.rglob('*.png')) / 1024**3
        cached_size = sum(f.stat().st_size for f in output_root.rglob('*.png')) / 1024**3
        print(f"\nStorage comparison:")
        print(f"  Original images: {original_size:.2f} GB")
        print(f"  Cached images:   {cached_size:.2f} GB")
        print(f"  Reduction:       {(1 - cached_size/original_size)*100:.1f}%")
    except:
        pass

if __name__ == '__main__':
    # Parse command line args
    target_size = (544, 424)  # Default to 1/4 of winner's size
    data_root = 'data/train'
    num_workers = 6

    if '--size' in sys.argv:
        idx = sys.argv.index('--size')
        w, h = sys.argv[idx + 1].split('x')
        target_size = (int(w), int(h))

    if '--input' in sys.argv:
        idx = sys.argv.index('--input')
        data_root = sys.argv[idx + 1]

    if '--workers' in sys.argv:
        idx = sys.argv.index('--workers')
        num_workers = int(sys.argv[idx + 1])

    print("Image Preprocessing & Caching (Parallel)")
    print("=" * 70)

    preprocess_images(data_root=data_root, target_size=target_size, num_workers=num_workers)

    print("\nTo use cached images in training, update your Dataset to:")
    print(f"  data_root = '{data_root}_cached_{target_size[0]}x{target_size[1]}'")
