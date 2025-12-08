#!/usr/bin/env python3
"""
Stage 2: U-Net for ECG Trace Segmentation

Architecture:
- Input: Aligned ECG image [3, H, W]
- Output: Trace segmentation mask [1, H, W]
- Post-processing: Extract Y-positions from mask
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double convolution block with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UpConvBlock(nn.Module):
    """Upsampling block with skip connection."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle size mismatch (padding differences)
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                      diffY // 2, diffY - diffY // 2])

        # Concatenate skip connection
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class ECGTraceUNet(nn.Module):
    """
    U-Net for ECG trace segmentation.

    Input: [B, 3, H, W] - RGB ECG image (or grayscale replicated to 3 channels)
    Output: [B, 1, H, W] - Binary trace segmentation mask (probability)
    """

    def __init__(self, in_channels=3, out_channels=1, base_filters=64):
        super().__init__()

        # Encoder (contracting path)
        self.enc1 = ConvBlock(in_channels, base_filters)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(base_filters, base_filters * 2)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(base_filters * 2, base_filters * 4)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(base_filters * 4, base_filters * 8)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(base_filters * 8, base_filters * 16)

        # Decoder (expanding path)
        self.dec4 = UpConvBlock(base_filters * 16, base_filters * 8)
        self.dec3 = UpConvBlock(base_filters * 8, base_filters * 4)
        self.dec2 = UpConvBlock(base_filters * 4, base_filters * 2)
        self.dec1 = UpConvBlock(base_filters * 2, base_filters)

        # Final output layer
        self.output = nn.Conv2d(base_filters, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder with skip connections
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        e4 = self.enc4(p3)
        p4 = self.pool4(e4)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder with skip connections
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        # Output (sigmoid for binary segmentation)
        out = torch.sigmoid(self.output(d1))

        return out


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    Better than BCE for imbalanced data (trace pixels << background pixels).
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        Args:
            pred: [B, 1, H, W] predicted probabilities
            target: [B, 1, H, W] ground truth binary mask
        """
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Combined Dice + BCE loss.
    Dice for region overlap, BCE for pixel-wise accuracy.
    """

    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCELoss()

    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        return self.dice_weight * dice + self.bce_weight * bce


def extract_trace_positions(trace_mask, threshold=0.5):
    """
    Extract Y-positions of ECG trace from segmentation mask.

    Args:
        trace_mask: [H, W] segmentation mask (probability or binary)
        threshold: Threshold for binarization

    Returns:
        y_positions: [W] array of Y-positions (one per column)
    """
    import numpy as np

    H, W = trace_mask.shape
    y_positions = np.zeros(W, dtype=np.float32)

    # Binarize if needed
    if trace_mask.max() <= 1.0:
        binary_mask = (trace_mask > threshold).astype(np.float32)
    else:
        binary_mask = trace_mask

    # For each column, find center of mass of trace pixels
    for x in range(W):
        column = binary_mask[:, x]

        if column.sum() > 0:
            # Center of mass (weighted average)
            y_coords = np.arange(H)
            y_pos = (y_coords * column).sum() / column.sum()
            y_positions[x] = y_pos
        else:
            # No trace detected, use interpolation or previous value
            if x > 0:
                y_positions[x] = y_positions[x - 1]
            else:
                y_positions[x] = H // 2  # Default to middle

    return y_positions


def test_model():
    """Test the U-Net architecture."""
    import torch

    # Create model
    model = ECGTraceUNet(in_channels=3, out_channels=1, base_filters=32)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"ECG Trace U-Net Architecture:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Test forward pass
    batch_size = 2
    height = 512
    width = 512

    x = torch.randn(batch_size, 3, height, width)

    print(f"\nTest forward pass:")
    print(f"  Input shape: {x.shape}")

    with torch.no_grad():
        out = model(x)

    print(f"  Output shape: {out.shape}")
    print(f"  Output range: [{out.min():.4f}, {out.max():.4f}]")

    # Test loss
    target = torch.randint(0, 2, (batch_size, 1, height, width)).float()

    criterion = CombinedLoss()
    loss = criterion(out, target)

    print(f"\nTest loss:")
    print(f"  Combined loss: {loss.item():.4f}")

    # Test trace extraction
    import numpy as np
    mask = out[0, 0].numpy()  # First image in batch
    y_positions = extract_trace_positions(mask)

    print(f"\nTrace extraction:")
    print(f"  Extracted {len(y_positions)} Y-positions")
    print(f"  Y range: [{y_positions.min():.1f}, {y_positions.max():.1f}]")


if __name__ == '__main__':
    test_model()
