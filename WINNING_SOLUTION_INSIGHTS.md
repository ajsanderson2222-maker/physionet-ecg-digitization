# Insights from Winning Solution (physio-v2-2-public.ipynb)

## Three-Stage Pipeline

### Stage 0: Image Normalization
- Rotation correction using keypoint detection
- Homography transformation to normalize image orientation

### Stage 1: Grid Rectification
- **Uses neural network to detect gridpoints**
- Rectifies image based on detected grid
- Output: Grid-aligned, rectified ECG image

### Stage 2: Signal Extraction
- Uses neural network to predict pixel positions of ECG traces
- Converts pixels to millivolts
- Outputs time-series values for each lead

## Critical Calibration Parameters (Hardcoded)

```python
# Image cropping (after rectification)
x0, x1 = 0, 2176  # Horizontal crop (width)
y0, y1 = 0, 1696  # Vertical crop (height)

# Zero baseline positions (in pixels from top) for each of 4 rows
zero_mv = [703.5, 987.5, 1271.5, 1531.5]

# CRITICAL: Calibration factor
mv_to_pixel = 78.3  # 78.3 pixels = 1 millivolt

# Time range (horizontal pixels to extract signal from)
t0, t1 = 117, 2081  # Signal starts at x=117, ends at x=2081
```

## Grid Calibration Analysis

From `mv_to_pixel = 78.3`:
- 78.3 pixels = 1 mV
- Standard ECG: 10mm = 1mV
- Therefore: **78.3 pixels = 10mm**
- **Pixels per mm: 7.83**

This matches our detection (~8 pixels per small box)!

## Lead Layout (Confirmed)

The `series_dict` function reveals the exact layout:

```python
Row 0: ['I',   'aVR', 'V1', 'V4']  # First 3 rows divided into 4 columns
Row 1: ['II',  'aVL', 'V2', 'V5']
Row 2: ['III', 'aVF', 'V3', 'V6']
Row 3: 'II'  # Full-width rhythm strip (Lead II long version)
```

## Signal Extraction Formula

```python
series = (zero_mv - series_in_pixel) / mv_to_pixel
```

Where:
- `zero_mv`: Baseline position (in pixels) for each row
- `series_in_pixel`: Detected y-coordinate of ECG trace (in pixels)
- `mv_to_pixel`: Calibration factor (78.3)

## Key Insights for Our Implementation

1. **Grid detection is ESSENTIAL**
   - They use it for image rectification
   - Ensures signals are properly aligned horizontally

2. **Zero baseline detection is critical**
   - Need to find the zero-voltage line for each row
   - Used as reference point for mV conversion

3. **Accurate calibration matters**
   - The `mv_to_pixel = 78.3` constant is crucial
   - We need to estimate this from grid spacing

4. **Layout is standardized**
   - 4 rows, first 3 have 4 columns each
   - This confirms our LEAD_LAYOUT is correct!

5. **Signal extraction approaches**
   - Winning solution: Deep learning (neural network predicts trace positions)
   - Alternative: Classical CV (trace black pixels, follow curve)

## Our Next Steps

1. ✓ Grid detection (gradient-based) - DONE
2. ✓ Region boundaries (4x3 + rhythm strip) - DONE
3. **TODO: Grid rectification** - warp image so grid is perfectly aligned
4. **TODO: Detect zero baselines** - find reference line for each row
5. **TODO: Trace ECG curves** - follow the black signal line
6. **TODO: Convert to millivolts** - use detected grid spacing and zero baseline
