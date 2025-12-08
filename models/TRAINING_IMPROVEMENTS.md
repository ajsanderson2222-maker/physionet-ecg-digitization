# Stage 2 Training Improvements

## Problem Diagnosis

**Current Performance:**
- Validation Dice: 0.4689 (poor - should be >0.80)
- Model predictions: 0.00-0.12% non-zero pixels per channel
- Training targets: 0.24-0.40% non-zero pixels per channel
- **Severe underfitting** - model barely predicts any traces

**Root Cause:**
- Extreme class imbalance (99.7% background, 0.3% signal)
- Loss function not penalizing false negatives (missed traces) enough
- Model learns to predict background (safer, lower loss)

## Recommended Fixes (Priority Order)

### 1. **Increase Tversky Loss Weight for False Negatives** ⚡ HIGH PRIORITY

Current training uses:
```python
CombinedLossImproved(
    focal_weight=0.5,
    dice_weight=0.3,
    tversky_weight=0.2,
    focal_alpha=0.25,
    focal_gamma=2.0
)
```

**Change to:**
```python
CombinedLossImproved(
    focal_weight=0.3,        # Reduce focal
    dice_weight=0.2,         # Reduce dice
    tversky_weight=0.5,      # INCREASE tversky (penalizes false negatives)
    focal_alpha=0.25,
    focal_gamma=2.0
)
```

And modify TverskyLoss to be more aggressive:
```python
TverskyLoss(alpha=0.8, beta=0.2)  # Was 0.7/0.3, now even more aggressive
```

### 2. **Increase Line Width** ⚡ HIGH PRIORITY

Current: `line_width=10`

**Change to:** `line_width=20`

Rationale:
- Thicker training masks = larger positive class
- Easier for model to learn initially
- Can fine-tune with thinner masks later

### 3. **Use Positive Class Weighting in Focal Loss** 🔥 CRITICAL

Add class weighting to explicitly tell the model to focus on the rare positive class:

```python
class FocalLossWeighted(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=10.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight  # NEW: weight positive class more

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)

        # Weighted BCE
        pos_loss = -target * torch.log(pred + 1e-7) * self.pos_weight
        neg_loss = -(1 - target) * torch.log(1 - pred + 1e-7)
        bce = pos_loss + neg_loss

        p_t = pred * target + (1 - pred) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma

        focal_loss = self.alpha * focal_weight * bce
        return focal_loss.mean()
```

Use `pos_weight=20.0` or higher (since positive class is 0.3% = 1/300 ratio).

### 4. **Switch to Gaussian Heatmaps** 🎯 MEDIUM PRIORITY

Instead of binary masks, use Gaussian heatmaps (smoother targets):

```python
train_dataset = ECGMultiChannelDataset(
    ...
    use_gaussian=True,  # Instead of False
    sigma=7.0,          # Gaussian width
    ...
)
```

Benefits:
- Smoother targets, easier to learn
- Gradient flow is better near trace boundaries
- Less sensitive to exact pixel alignment

### 5. **Training Hyperparameters**

Current issues:
- May have stopped too early (patience=10, stopped at epoch 50)
- Learning rate schedule may not be optimal

**Changes:**
```python
--epochs 100              # Train longer (was 50)
--patience 20             # More patience (was 10)
--lr 1e-3                 # Higher initial LR (was 1e-4)
--batch-size 8            # Larger batches if GPU allows (was 4)
--line-width 20           # Thicker masks (was 10)
```

### 6. **Curriculum Learning** 📚 ADVANCED

Start with easier examples, progressively harder:

1. **Phase 1 (epochs 1-30)**: Train on clean images (-0001.png) with thick masks (line_width=20)
2. **Phase 2 (epochs 31-60)**: Switch to thinner masks (line_width=15)
3. **Phase 3 (epochs 61-100)**: Fine-tune on distorted images (-0003.png)

### 7. **Monitor Training Metrics**

Add logging to track:
- Per-channel Dice scores (see which leads are failing)
- False negative rate (how many trace pixels are missed)
- False positive rate (how many background pixels are wrongly predicted)
- Prediction sparsity (% non-zero pixels in output)

Expected during training:
- Training Dice should reach >0.90
- Validation Dice should reach >0.80
- Prediction sparsity should match training target (~0.3%)

## Quick Fix to Try First

**Minimal changes for immediate improvement:**

```bash
./venv/bin/python models/stage2_train_improved.py \
    --epochs 100 \
    --batch-size 8 \
    --lr 1e-3 \
    --line-width 20 \
    --patience 20
```

Then modify `stage2_train_improved.py`:

```python
# Line 374: Change loss weights
criterion = CombinedLossImproved(
    focal_weight=0.2,      # Reduced
    dice_weight=0.2,       # Reduced
    tversky_weight=0.6,    # INCREASED (penalize missed traces)
    focal_alpha=0.25,
    focal_gamma=2.0
)

# Line 110 in stage2_unet_improved.py: Make Tversky more aggressive
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.8, beta=0.2, smooth=1.0):  # Changed from 0.7/0.3
        ...
```

## Expected Results After Fixes

- **Validation Dice**: >0.80 (currently 0.4689)
- **Prediction sparsity**: ~0.25% (currently ~0.05%)
- **SNR**: >15 dB on clean images (currently -5.71 dB)
- **Non-zero predictions**: All 12 channels should have significant predictions

## Success Criteria

✅ Validation Dice > 0.80
✅ All 12 leads show visible predictions in overlay
✅ Extracted signals match ground truth shape
✅ SNR > 15 dB on validation set
