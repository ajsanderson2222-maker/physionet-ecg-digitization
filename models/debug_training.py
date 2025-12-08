#!/usr/bin/env python3
"""
Debug script to understand why training isn't working.
Tests gradient flow and loss sensitivity.
"""

import sys
sys.path.insert(0, 'src')

import torch
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Import from training script
import sys
sys.path.insert(0, 'models')
from stage0_train_fast import Stage0NetFast, apply_homography_batch, compute_homography_matrix_torch


def test_gradient_flow():
    """Test if gradients flow through the homography operation."""
    print("\n" + "="*70)
    print("TEST 1: Gradient Flow")
    print("="*70)

    # Create dummy input
    batch_size = 2
    img = torch.randn(batch_size, 3, 424, 544, requires_grad=False)
    target = torch.randn(batch_size, 3, 424, 544, requires_grad=False)

    # Create keypoints that require gradients
    keypoints = torch.tensor([
        [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75],
        [0.3, 0.3, 0.7, 0.3, 0.7, 0.7, 0.3, 0.7]
    ], requires_grad=True)

    print(f"Initial keypoints:\n{keypoints}")

    # Apply homography
    warped = apply_homography_batch(img, keypoints)

    # Compute loss
    loss = F.l1_loss(warped, target)

    print(f"\nLoss: {loss.item():.4f}")

    # Backward
    loss.backward()

    if keypoints.grad is not None:
        print(f"\n✓ Gradients exist!")
        print(f"Gradient magnitude: {keypoints.grad.abs().mean().item():.6f}")
        print(f"Gradient:\n{keypoints.grad}")

        if keypoints.grad.abs().max() < 1e-6:
            print("⚠ WARNING: Gradients are extremely small!")
    else:
        print("✗ NO GRADIENTS! This is the problem.")

    return keypoints.grad is not None and keypoints.grad.abs().max() > 1e-6


def test_loss_sensitivity():
    """Test how sensitive the loss is to keypoint changes."""
    print("\n" + "="*70)
    print("TEST 2: Loss Sensitivity")
    print("="*70)

    # Load a real training image
    data_root = Path('data/train')
    patient_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    if len(patient_dirs) == 0:
        print("No training data found!")
        return False

    patient_id = patient_dirs[0].name
    distorted_path = patient_dirs[0] / f'{patient_id}-0003.png'
    clean_path = patient_dirs[0] / f'{patient_id}-0001.png'

    # Load images
    distorted = cv2.imread(str(distorted_path))
    distorted = cv2.cvtColor(distorted, cv2.COLOR_BGR2RGB)
    clean = cv2.imread(str(clean_path))
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)

    # Resize
    H, W = 424, 544
    distorted = cv2.resize(distorted, (W, H))
    clean = cv2.resize(clean, (W, H))

    # Convert to tensors
    distorted_t = torch.from_numpy(distorted.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    clean_t = torch.from_numpy(clean.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0

    print(f"Testing on: {patient_id}")

    # Test different keypoint configurations
    configs = {
        'Identity (no warp)': torch.tensor([[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]]),
        'Centered 25%': torch.tensor([[0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]]),
        'Centered 40%': torch.tensor([[0.4, 0.4, 0.6, 0.4, 0.6, 0.6, 0.4, 0.6]]),
        'Slightly rotated': torch.tensor([[0.1, 0.15, 0.9, 0.1, 0.85, 0.9, 0.05, 0.85]]),
    }

    losses = {}
    for name, kp in configs.items():
        warped = apply_homography_batch(distorted_t, kp)
        loss = F.l1_loss(warped, clean_t)
        losses[name] = loss.item()
        print(f"\n{name}:")
        print(f"  Keypoints: {kp[0].tolist()}")
        print(f"  Loss: {loss.item():.4f}")

    # Check if loss varies significantly
    loss_range = max(losses.values()) - min(losses.values())
    print(f"\nLoss range: {loss_range:.4f}")

    if loss_range < 0.01:
        print("⚠ WARNING: Loss barely changes with different keypoints!")
        print("This means the loss is not sensitive enough to guide learning.")
        return False
    else:
        print("✓ Loss is sensitive to keypoint changes.")
        return True


def test_model_gradients():
    """Test if the model's parameters receive gradients."""
    print("\n" + "="*70)
    print("TEST 3: Model Parameter Gradients")
    print("="*70)

    # Create model
    model = Stage0NetFast(pretrained=False)
    model.eval()

    # Create dummy input
    img = torch.randn(2, 3, 424, 544)
    target = torch.randn(2, 3, 424, 544)

    # Forward pass
    keypoints = model(img)
    print(f"Predicted keypoints:\n{keypoints}")

    warped = apply_homography_batch(img, keypoints)
    loss = F.l1_loss(warped, target)

    # Backward
    loss.backward()

    # Check gradients on final layer
    last_linear = model.fc[-2]  # Linear layer before Sigmoid

    if last_linear.weight.grad is not None:
        grad_magnitude = last_linear.weight.grad.abs().mean().item()
        print(f"\n✓ Model parameters have gradients!")
        print(f"Final layer weight gradient magnitude: {grad_magnitude:.6f}")

        if grad_magnitude < 1e-7:
            print("⚠ WARNING: Gradients are extremely small!")
            return False
        else:
            print("✓ Gradient magnitude seems reasonable.")
            return True
    else:
        print("✗ NO GRADIENTS on model parameters!")
        return False


def test_initialization_strength():
    """Test how strong the initialization bias is."""
    print("\n" + "="*70)
    print("TEST 4: Initialization Strength")
    print("="*70)

    model = Stage0NetFast(pretrained=False)

    # Get the final layer
    last_linear = model.fc[-2]

    print(f"Bias values: {last_linear.bias.data}")
    print(f"Bias magnitude: {last_linear.bias.data.abs().mean().item():.4f}")

    # Test predictions on random inputs
    predictions = []
    for _ in range(5):
        img = torch.randn(1, 3, 424, 544)
        kp = model(img)
        predictions.append(kp[0])

    predictions = torch.stack(predictions)
    print(f"\nPredictions on random inputs:")
    print(predictions)

    variance = predictions.var(dim=0).mean().item()
    print(f"\nVariance across predictions: {variance:.6f}")

    if variance < 0.0001:
        print("⚠ WARNING: Model always predicts the same thing!")
        print("Initialization is too strong, gradients can't overcome it.")
        return False
    else:
        print("✓ Model predictions vary.")
        return True


def main():
    print("\n" + "#"*70)
    print("# TRAINING DEBUG DIAGNOSTICS")
    print("#"*70)

    results = {}

    # Run tests
    results['gradient_flow'] = test_gradient_flow()
    results['loss_sensitivity'] = test_loss_sensitivity()
    results['model_gradients'] = test_model_gradients()
    results['initialization'] = test_initialization_strength()

    # Summary
    print("\n" + "#"*70)
    print("# SUMMARY")
    print("#"*70)

    all_passed = all(results.values())

    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")

    if all_passed:
        print("\n✓ All tests passed! Training should work.")
    else:
        print("\n✗ Some tests failed. These are likely blocking training.")

        # Provide specific guidance
        if not results['gradient_flow']:
            print("\n→ FIX: Gradients not flowing through homography operation.")
            print("  This is a fundamental issue with the implementation.")

        if not results['loss_sensitivity']:
            print("\n→ FIX: Loss is not sensitive to keypoint changes.")
            print("  Try using a different loss function or add auxiliary losses.")

        if not results['model_gradients']:
            print("\n→ FIX: Model parameters not receiving gradients.")
            print("  Check if operations are differentiable.")

        if not results['initialization']:
            print("\n→ FIX: Initialization is too strong.")
            print("  Reduce initialization bias magnitude or increase learning rate.")


if __name__ == '__main__':
    main()
