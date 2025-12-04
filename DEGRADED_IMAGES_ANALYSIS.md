# Degraded Images Analysis

## Executive Summary

**Testing Result**: Document extraction + FFT achieves only **32.2% success rate** on degraded images.

**Key Finding**: The root cause is that **FFT cannot detect periodic patterns in severely degraded grids**, even when document extraction succeeds (83.3% extraction rate on failures).

## Test Results

### Overall Performance (30 records, 6 variants each = 180 images)

- **Success Rate**: 58/180 (32.2%)
- **Mean Error**: 196.9% (extremely high)
- **Median Error**: 161.5%

### Per-Variant Performance

| Variant | Success Rate | Avg Error | Notes |
|---------|--------------|-----------|-------|
| -0005   | 19/30 (63.3%) | 87.4% | Best performing - mild degradation |
| -0006   | 6/30 (20.0%)  | 237.9% | Severe degradation |
| -0009   | 8/30 (26.7%)  | 297.9% | Extreme warping |
| -0010   | 6/30 (20.0%)  | 191.0% | Severe degradation |
| -0011   | 6/30 (20.0%)  | 215.1% | Severe degradation |
| -0012   | 13/30 (43.3%) | 157.5% | Moderate degradation |

## Failure Analysis

### Document Extraction Performance

On 6 worst failure cases:
- **Document extraction succeeded**: 5/6 (83.3%)
- **FFT still failed**: Even with successful extraction, grid detection fails

**Conclusion**: Document extraction is working, but the grid itself is too degraded for FFT frequency analysis.

### Visual Analysis

Generated failure visualizations saved to `outputs/failure_analysis_*.png` (all <1MB):
- `failure_analysis_0005.png`: 591KB
- `failure_analysis_0006.png`: 296KB
- `failure_analysis_0009.png`: 643KB
- `failure_analysis_0010.png`: 651KB
- `failure_analysis_0011.png`: 642KB
- `failure_analysis_0012.png`: 537KB

## Root Cause

The degraded images have one or more of these issues:

1. **Grid lines too faint**: FFT cannot detect weak periodic signals
2. **Non-uniform degradation**: Grid spacing varies across image
3. **Severe warping**: Perspective distortion too extreme for FFT
4. **Grid damage**: Physical damage/artifacts disrupt periodic pattern
5. **Low contrast**: Poor separation between grid and background

## Recommendations

### Option A: Focus on Clean Images First ✓ RECOMMENDED

**Rationale**:
- Clean images (-0001) have 100% success rate with FFT (tested on 20 samples, 0.4% error)
- Build complete pipeline (grid detection → rectification → signal extraction) on clean data
- Defer degraded image support until core pipeline is working

**Benefits**:
- Faster development of core functionality
- Establish baseline accuracy before tackling harder cases
- Test set uses clean images anyway (according to competition)

**Implementation Path**:
1. ✓ Grid detection with FFT (DONE - 100% on clean images)
2. Grid rectification (dewarp based on detected lines)
3. Zero baseline detection
4. ECG signal extraction
5. Validate against ground truth

### Option B: Improve Degraded Image Support

**Approaches to consider** (if needed later):

1. **Hybrid Detection**: Fall back to alternative methods when FFT fails
   - Try Hough line detection
   - Use template matching
   - Apply machine learning-based grid detection

2. **Manual Calibration**: Use known calibration factor (78.3 px/mV)
   - Skip grid detection on very degraded images
   - Assume standard calibration
   - May reduce accuracy but better than complete failure

3. **Use Clean Variant**: When multiple variants available
   - Training data has both clean (-0001) and degraded versions
   - Always prefer clean variant for processing
   - Use degraded only when clean unavailable

### Option C: Advanced ML Approach

**For future consideration**:
- Train neural network to detect grid lines (e.g., U-Net)
- More robust to degradation than classical CV methods
- Requires labeled training data
- Higher complexity and compute requirements

## Current Status

✓ **Completed**:
1. FFT-based grid detection (100% on clean images)
2. Document extraction pipeline
3. Large-scale testing on degraded images
4. Failure analysis and visualization

**Next Steps** (Recommended: Option A):
1. Implement grid rectification on clean images
2. Detect zero baseline
3. Extract ECG signals
4. Validate against ground truth CSVs
5. Revisit degraded images after core pipeline works

## Files Generated

- `outputs/degraded_dataset_results.csv`: Full test results (180 images)
- `outputs/failure_analysis_0005.png` through `0012.png`: Visual failure analysis
- `test_degraded_dataset.py`: Testing script
- `analyze_failures.py`: Failure analysis script

## Conclusion

**Recommendation**: Proceed with **Option A** - focus on clean images first.

The document extraction + FFT approach works excellently on clean images (100% success, 0.4% error) but is insufficient for severely degraded images (32% success). Rather than spending time fixing degraded image support now, we should:

1. Complete the full pipeline on clean images
2. Validate against ground truth
3. Return to degraded image support later if needed

This approach maximizes development efficiency and ensures we have a working baseline before tackling harder cases.
