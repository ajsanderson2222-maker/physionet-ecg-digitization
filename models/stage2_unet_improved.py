#!/usr/bin/env python3
"""
Stage 2: Improved U-Net for ECG Trace Segmentation

Improvements:
1. Attention gates for better feature focus
2. Focal Loss for handling class imbalance
3. Multi-channel output (12 leads separately)
4. Gaussian heatmap support
5. Direct Y-coordinate regression option
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# =============================================================================
# Loss Functions
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    FL(p) = -alpha * (1-p)^gamma * log(p)

    Focuses learning on hard examples by down-weighting easy ones.
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        # pred: [B, C, H, W] logits or probabilities
        # target: [B, C, H, W] binary targets

        # Apply sigmoid if needed
        if pred.min() < 0 or pred.max() > 1:
            pred = torch.sigmoid(pred)

        # Compute focal loss
        bce = F.binary_cross_entropy(pred, target, reduction='none')

        p_t = pred * target + (1 - pred) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma

        focal_loss = self.alpha * focal_weight * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class DiceLoss(nn.Module):
    """Dice loss for segmentation."""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class TverskyLoss(nn.Module):
    """
    Tversky Loss - asymmetric, better for imbalanced data.
    alpha > beta: penalize false negatives more (missing traces)
    """
    def __init__(self, alpha=0.7, beta=0.3, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        pred_flat = pred.view(-1)
        target_flat = target.view(-1)

        TP = (pred_flat * target_flat).sum()
        FP = ((1 - target_flat) * pred_flat).sum()
        FN = (target_flat * (1 - pred_flat)).sum()

        tversky = (TP + self.smooth) / (TP + self.alpha * FN + self.beta * FP + self.smooth)
        return 1.0 - tversky


class CombinedLossImproved(nn.Module):
    """Combined loss with Focal, Dice, and optional Tversky."""
    def __init__(self, focal_weight=0.5, dice_weight=0.3, tversky_weight=0.2,
                 focal_alpha=0.25, focal_gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss()
        self.tversky = TverskyLoss(alpha=0.7, beta=0.3)

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight

    def forward(self, pred, target):
        loss = 0.0
        if self.focal_weight > 0:
            loss += self.focal_weight * self.focal(pred, target)
        if self.dice_weight > 0:
            loss += self.dice_weight * self.dice(pred, target)
        if self.tversky_weight > 0:
            loss += self.tversky_weight * self.tversky(pred, target)
        return loss


# =============================================================================
# Attention Gate
# =============================================================================

class AttentionGate(nn.Module):
    """
    Attention Gate for U-Net skip connections.
    Learns to weight features from skip connection based on gating signal.
    """
    def __init__(self, F_g, F_l, F_int):
        """
        Args:
            F_g: Number of channels in gating signal (from decoder)
            F_l: Number of channels in skip connection (from encoder)
            F_int: Number of intermediate channels
        """
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        Args:
            g: Gating signal from decoder [B, F_g, H, W]
            x: Skip connection from encoder [B, F_l, H, W]
        Returns:
            Attended skip connection [B, F_l, H, W]
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # Handle size mismatch
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


# =============================================================================
# Attention U-Net with Multi-Channel Output
# =============================================================================

class ConvBlock(nn.Module):
    """Double convolution block."""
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


class AttentionUNet(nn.Module):
    """
    Attention U-Net with multi-channel output.

    Improvements over standard U-Net:
    1. Attention gates on skip connections
    2. Optional multi-channel output (12 leads)
    3. Deeper architecture option
    """
    def __init__(self, in_channels=3, out_channels=1, base_filters=64,
                 use_attention=True, num_leads=None):
        """
        Args:
            in_channels: Input image channels (3 for RGB)
            out_channels: Output channels (1 for binary, 12 for per-lead)
            base_filters: Base number of filters (doubles each level)
            use_attention: Whether to use attention gates
            num_leads: If set, output separate channel per lead
        """
        super().__init__()

        self.use_attention = use_attention

        if num_leads is not None:
            out_channels = num_leads

        f = base_filters

        # Encoder
        self.enc1 = ConvBlock(in_channels, f)
        self.enc2 = ConvBlock(f, f*2)
        self.enc3 = ConvBlock(f*2, f*4)
        self.enc4 = ConvBlock(f*4, f*8)

        # Bottleneck
        self.bottleneck = ConvBlock(f*8, f*16)

        # Decoder with attention
        self.up4 = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.att4 = AttentionGate(F_g=f*8, F_l=f*8, F_int=f*4) if use_attention else None
        self.dec4 = ConvBlock(f*16, f*8)

        self.up3 = nn.ConvTranspose2d(f*8, f*4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=f*4, F_l=f*4, F_int=f*2) if use_attention else None
        self.dec3 = ConvBlock(f*8, f*4)

        self.up2 = nn.ConvTranspose2d(f*4, f*2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=f*2, F_l=f*2, F_int=f) if use_attention else None
        self.dec2 = ConvBlock(f*4, f*2)

        self.up1 = nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2)
        self.att1 = AttentionGate(F_g=f, F_l=f, F_int=f//2) if use_attention else None
        self.dec1 = ConvBlock(f*2, f)

        # Output
        self.out_conv = nn.Conv2d(f, out_channels, kernel_size=1)

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))

        # Decoder with attention
        d4 = self.up4(b)
        if d4.shape[2:] != e4.shape[2:]:
            d4 = F.interpolate(d4, size=e4.shape[2:], mode='bilinear', align_corners=True)
        if self.use_attention and self.att4 is not None:
            e4 = self.att4(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode='bilinear', align_corners=True)
        if self.use_attention and self.att3 is not None:
            e3 = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=True)
        if self.use_attention and self.att2 is not None:
            e2 = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=True)
        if self.use_attention and self.att1 is not None:
            e1 = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        # Output
        out = self.out_conv(d1)
        out = torch.sigmoid(out)

        return out


# =============================================================================
# Direct Y-Coordinate Regression Network
# =============================================================================

class YCoordinateRegressor(nn.Module):
    """
    Direct Y-coordinate regression network.

    Instead of segmentation, directly predicts Y-position of each lead
    for each column in the image.

    Input: [B, 3, H, W] RGB image
    Output: [B, 12, num_columns] Y-coordinates (normalized 0-1)
    """
    def __init__(self, in_channels=3, num_leads=12, num_columns=512, base_filters=64):
        super().__init__()

        self.num_leads = num_leads
        self.num_columns = num_columns

        # Encoder (shared backbone)
        self.encoder = nn.Sequential(
            ConvBlock(in_channels, base_filters),
            nn.MaxPool2d(2),
            ConvBlock(base_filters, base_filters*2),
            nn.MaxPool2d(2),
            ConvBlock(base_filters*2, base_filters*4),
            nn.MaxPool2d(2),
            ConvBlock(base_filters*4, base_filters*8),
            nn.MaxPool2d(2),
            ConvBlock(base_filters*8, base_filters*8),
        )

        # Global pooling over height, keep width
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, num_columns))

        # Per-lead regression heads
        self.lead_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(base_filters*8, base_filters*2, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(base_filters*2, base_filters, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(base_filters, 1, kernel_size=1),
                nn.Sigmoid()  # Output in [0, 1] for normalized Y
            )
            for _ in range(num_leads)
        ])

    def forward(self, x):
        # Encode
        features = self.encoder(x)  # [B, C, H', W']

        # Pool to [B, C, 1, num_columns]
        pooled = self.adaptive_pool(features)  # [B, C, 1, num_columns]
        pooled = pooled.squeeze(2)  # [B, C, num_columns]

        # Per-lead regression
        outputs = []
        for head in self.lead_heads:
            y = head(pooled)  # [B, 1, num_columns]
            outputs.append(y)

        # Stack: [B, 12, num_columns]
        output = torch.cat(outputs, dim=1)

        return output


class YCoordinateLoss(nn.Module):
    """
    Loss for Y-coordinate regression.
    Combines MSE with smoothness penalty.
    """
    def __init__(self, mse_weight=1.0, smooth_weight=0.1):
        super().__init__()
        self.mse_weight = mse_weight
        self.smooth_weight = smooth_weight

    def forward(self, pred, target, valid_mask=None):
        """
        Args:
            pred: [B, 12, num_columns] predicted Y-coordinates
            target: [B, 12, num_columns] ground truth Y-coordinates
            valid_mask: [B, 12, num_columns] binary mask for valid positions
        """
        if valid_mask is not None:
            # Only compute loss on valid positions
            mse = ((pred - target) ** 2 * valid_mask).sum() / (valid_mask.sum() + 1e-6)
        else:
            mse = F.mse_loss(pred, target)

        # Smoothness penalty (penalize large jumps between adjacent columns)
        diff = pred[:, :, 1:] - pred[:, :, :-1]
        smoothness = (diff ** 2).mean()

        return self.mse_weight * mse + self.smooth_weight * smoothness


# =============================================================================
# Gaussian Heatmap Generator
# =============================================================================

def create_gaussian_heatmap(y_positions, height, sigma=5.0):
    """
    Create Gaussian heatmap from Y-positions.

    Args:
        y_positions: [num_columns] Y-coordinates
        height: Image height
        sigma: Gaussian standard deviation

    Returns:
        heatmap: [height, num_columns] Gaussian heatmap
    """
    num_columns = len(y_positions)
    heatmap = np.zeros((height, num_columns), dtype=np.float32)

    y_coords = np.arange(height).reshape(-1, 1)  # [H, 1]

    for col_idx, y in enumerate(y_positions):
        if np.isnan(y) or y < 0 or y >= height:
            continue

        # Gaussian centered at y
        gaussian = np.exp(-((y_coords - y) ** 2) / (2 * sigma ** 2))
        heatmap[:, col_idx] = gaussian.squeeze()

    return heatmap


def create_multichannel_gaussian_mask(csv_path, image_shape, mapper, sigma=7.0):
    """
    Create 12-channel Gaussian heatmap mask (one per lead).

    Args:
        csv_path: Path to ground truth CSV
        image_shape: (H, W) of image
        mapper: SignalToPixelMapper instance
        sigma: Gaussian sigma (larger = thicker traces)

    Returns:
        masks: [12, H, W] Gaussian heatmaps per lead
    """
    import pandas as pd

    H, W = image_shape
    leads = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

    df = pd.read_csv(csv_path)
    masks = np.zeros((12, H, W), dtype=np.float32)

    for lead_idx, lead_name in enumerate(leads):
        if lead_name not in df.columns:
            continue

        signal_mv = df[lead_name].values

        if np.all(np.isnan(signal_mv)):
            continue

        try:
            x_pos, y_pos = mapper.signal_to_pixels(lead_name, signal_mv)

            # Create heatmap column by column
            for x, y in zip(x_pos, y_pos):
                if 0 <= x < W and 0 <= y < H:
                    # Add Gaussian at this position
                    y_coords = np.arange(H)
                    gaussian = np.exp(-((y_coords - y) ** 2) / (2 * sigma ** 2))
                    masks[lead_idx, :, int(x)] = np.maximum(masks[lead_idx, :, int(x)], gaussian)
        except:
            continue

    return masks


# =============================================================================
# Test Functions
# =============================================================================

def test_attention_unet():
    """Test Attention U-Net."""
    print("Testing Attention U-Net...")

    model = AttentionUNet(in_channels=3, out_channels=1, base_filters=32, use_attention=True)
    x = torch.randn(2, 3, 512, 512)

    with torch.no_grad():
        out = model(x)

    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test multi-channel
    model_mc = AttentionUNet(in_channels=3, out_channels=12, base_filters=32, num_leads=12)
    with torch.no_grad():
        out_mc = model_mc(x)
    print(f"  Multi-channel output shape: {out_mc.shape}")

    print("  ✓ Attention U-Net works!")


def test_y_regressor():
    """Test Y-coordinate regressor."""
    print("\nTesting Y-Coordinate Regressor...")

    model = YCoordinateRegressor(in_channels=3, num_leads=12, num_columns=512, base_filters=32)
    x = torch.randn(2, 3, 512, 512)

    with torch.no_grad():
        out = model(x)

    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")  # Should be [2, 12, 512]
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("  ✓ Y-Coordinate Regressor works!")


def test_losses():
    """Test loss functions."""
    print("\nTesting Loss Functions...")

    pred = torch.randn(2, 1, 64, 64)
    target = torch.randint(0, 2, (2, 1, 64, 64)).float()

    focal = FocalLoss()
    dice = DiceLoss()
    tversky = TverskyLoss()
    combined = CombinedLossImproved()

    print(f"  Focal Loss: {focal(pred, target).item():.4f}")
    print(f"  Dice Loss: {dice(pred, target).item():.4f}")
    print(f"  Tversky Loss: {tversky(pred, target).item():.4f}")
    print(f"  Combined Loss: {combined(pred, target).item():.4f}")
    print("  ✓ All losses work!")


if __name__ == '__main__':
    test_attention_unet()
    test_y_regressor()
    test_losses()
    print("\n✓ All tests passed!")
