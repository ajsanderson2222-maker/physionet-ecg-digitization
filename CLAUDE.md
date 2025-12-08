# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a PhysioNet ECG Digitization Challenge solution that converts scanned/photographed ECG paper printouts into digital time-series signals using computer vision and deep learning. The goal is to extract 12-lead ECG signals from images with various distortions (rotation, perspective warp, noise) and achieve high Signal-to-Noise Ratio (SNR).

**Target metric**: 21 dB SNR (current competition leader)

## Key Concepts

### ECG Image Format
- **12 leads total**: I, II, III, aVR, aVL, aVF, V1-V6
- **Layout**: 4 rows
  - Rows 0-2: 4 columns each (first 3 leads go across, 4th is rhythm strip preview)
  - Row 3: Full-width Lead II rhythm strip (10 seconds)
- **Grid**: 1mm and 5mm grid lines
- **Standard scales**:
  - Horizontal: 25 mm/s
  - Vertical: 10 mm/mV
- **Typical calibration**: ~7.8 pixels/mm, 78 pixels/mV

### Image Versions
Each patient has multiple image files:
- `-0001.png`: Clean reference image (generated digitally)
- `-0003.png` through `-0012.png`: Distorted versions (scanned, photographed, damaged, moldy, etc.)
- `.csv`: Ground truth signal data at 1025 Hz

### Competition Metric
Modified SNR (Signal-to-Noise Ratio) in dB:
- Aligns predictions with ground truth (max 0.2s time shift, removes DC offset)
- Computes signal power vs noise power across all 12 leads
- Final score: average SNR across all test images
- Higher is better; perfect reconstruction = 60 dB

## Development Commands

### Environment Setup
```bash
# Activate virtual environment
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Experiments
```bash
# Test baseline extraction on clean images
python experiments/test_0001_baseline.py

# Test extraction on distorted images
python experiments/test_0003_image.py

# Debug specific extraction issues
python experiments/debug_0003_extraction.py

# Analyze extraction methods
python experiments/analyze_what_works.py
```

### Training Models
```bash
# Stage 0: Generate homography labels from ORB+RANSAC
python models/generate_homography_labels.py

# Stage 0: Train supervised homography network
python models/stage0_train_supervised.py

# Stage 0: Run inference on specific distortion types
python models/stage0_infer_supervised.py
python models/stage0_infer_all_distortions.py

# Stage 1: Test grid rectification (robust version)
python models/stage01_pipeline_robust.py

# Stage 2: Generate segmentation masks from ground truth
python models/stage2_create_segmentation_masks.py

# Stage 2: Train U-Net (not yet implemented)
# python models/stage2_train.py
```

### Testing
Test files are located in the `test/` directory at the repository root.

## Architecture

### Current Approach: 3-Stage Deep Learning Pipeline

Inspired by the competition winner's approach, the solution is built as a multi-stage pipeline:

---

### **Stage 0: Homography Correction** ✅ **COMPLETE**

**Purpose**: Correct rotation and perspective distortion

**Approach**: Supervised learning with ORB+RANSAC labels
- **Label Generation**: Use ORB feature matching + RANSAC to compute ground truth homographies
  - Input: Distorted image + clean reference
  - Output: 3×3 homography matrix mapping distorted → clean
  - Dataset: 7,816 labeled pairs with quality metrics
  - File: `models/generate_homography_labels.py`

- **Network Architecture**: ResNet18-based regression
  - Input: Distorted ECG image [3, 544, 424]
  - Output: Normalized 3×3 homography matrix
  - Loss: MSE on normalized homography elements
  - Training: 50 epochs, best val_loss: 0.0006 at epoch 13
  - File: `models/stage0_train_supervised.py`

- **Key Implementation Details**:
  - Homographies normalized to [0,1] coordinate space (prevents huge loss values)
  - Handles different source/destination image dimensions correctly
  - Model: `models/models/stage0_supervised_best.pth`

**Results by Distortion Type** (Mean pixel difference vs clean reference):
- `-0003` (simple rotation): **21.70** (excellent)
- `-0011` (simple distortion): **23.28** (excellent)
- `-0004` (medium): **37.92** (good)
- `-0012` (medium-hard): **46.93** (good)
- `-0005`, `-0006`, `-0009`, `-0010` (hard): **57-74** (moderate)

**Files**:
- Training: `models/stage0_train_supervised.py`
- Inference: `models/stage0_infer_supervised.py`, `models/stage0_infer_all_distortions.py`
- Labels: `data/homography_labels.pkl`
- Results: `models/inference_results_all/`

---

### **Stage 1: Grid Rectification** ✅ **COMPLETE**

**Purpose**: Warp image so ECG grid becomes perfectly straight and evenly spaced

**Approach**: Classical CV with morphological filtering + RBF warping
- **Grid Detection**:
  - Morphological operations to isolate grid lines from ECG traces
  - Hough transform for robust line detection
  - Fallback to projection-based method if Hough fails

- **Rectification**:
  - Generate perfect grid positions (evenly spaced)
  - Compute control points (actual grid → perfect grid)
  - Filter outlier displacements (>95th percentile)
  - Apply RBF (Radial Basis Function) warp with smoothing=20.0

- **Key Implementation Details**:
  - Grid lines isolated using morphological opening with rectangular kernels
  - Thin-plate spline kernel for smooth, non-linear warping
  - Handles NaN/invalid positions robustly
  - File: `src/grid_rectification_robust.py`

**Results** (Improvement over Stage 0):
- `-0003` (easy): **+0.00** (Stage 0 already perfect)
- `-0004` (medium): **+1.53** (small improvement)
- `-0006` (hard): **+2.21** average, best case **+6.63** (76.39 → 69.76)

**Observations**:
- Provides marginal improvements on well-aligned images
- More beneficial for harder distortions with local warping
- Grid detection sometimes struggles (falls back to projection method)

**Files**:
- Core: `src/grid_rectification_robust.py`
- Pipeline: `models/stage01_pipeline_robust.py`
- Results: `models/stage01_robust_results/`

---

### **Stage 2: Signal Extraction** 🚧 **IN PROGRESS**

**Purpose**: Extract ECG signal traces from aligned images as pixel Y-positions, then convert to mV

**Approach**: U-Net semantic segmentation

- **Dataset Preparation**:
  - Load ground truth signals from CSV (1025 Hz, mV values)
  - Map signals to pixel positions using calibration (78 px/mV, 195 px/sec)
  - Generate binary segmentation masks (trace=1, background=0)
  - Handle NaN values via interpolation
  - Files: `models/stage2_create_segmentation_masks.py`, `src/signal_to_pixel_mapper.py`

- **Network Architecture**: U-Net
  - Input: Aligned ECG image [B, 3, H, W]
  - Output: Trace segmentation mask [B, 1, H, W]
  - Architecture: 7.7M parameters, 4-level encoder-decoder with skip connections
  - Loss: Combined Dice + BCE (handles class imbalance)
  - File: `models/stage2_unet.py`

- **Post-processing**:
  - Extract Y-positions from mask (center of mass per column)
  - Convert Y-positions to mV using calibration
  - Sample at 1025 Hz to match ground truth format

**Status**: Foundation complete, ready for training
- ✅ U-Net architecture implemented and tested
- ✅ Signal-to-pixel mapper working (handles 12-lead layout)
- ✅ Mask generation script ready (handles NaN values)
- ⏳ PyTorch dataset class (pairs images with masks)
- ⏳ Training script
- ⏳ Inference + SNR evaluation

**Files**:
- U-Net: `models/stage2_unet.py`
- Mapper: `src/signal_to_pixel_mapper.py`
- Mask generation: `models/stage2_create_segmentation_masks.py`
- Dataset: `models/stage2_dataset.py` (incomplete)

---

### **Pipeline Summary & Key Learnings**

**Overall Progress**:
1. ✅ **Stage 0** (Homography): Achieving 21-74 pixel difference vs clean (excellent for simple distortions)
2. ✅ **Stage 1** (Grid Rectification): +0 to +6 improvement (marginal but helps harder cases)
3. 🚧 **Stage 2** (Signal Extraction): Foundation built, U-Net ready for training

**Key Technical Achievements**:
- Supervised learning with ORB+RANSAC labels (7,816 training pairs)
- Correct homography normalization handling different image dimensions
- Robust grid detection with morphological filtering + Hough transform
- U-Net architecture for trace segmentation (7.7M parameters)
- Signal-to-pixel mapping with proper ECG calibration (78 px/mV, 195 px/sec)

**Critical Bugs Fixed**:
1. **Homography normalization**: Must use correct source/dest dimensions (not the same!)
2. **Grid detection**: NaN handling in ground truth signals
3. **Coordinate systems**: Denormalization must match normalization dimensions

**Next Steps to Complete**:
1. Generate full segmentation mask dataset (977 patients)
2. Create PyTorch dataset (image + mask pairs)
3. Train U-Net on clean images first
4. Fine-tune on distorted images (transfer learning)
5. Implement SNR evaluation metric
6. Test on competition test set
7. Iterate to reach 21 dB target

---

### Previous Rule-Based Methods

Several classical CV approaches were explored before pivoting to deep learning:
- Threshold-based detection (best: 6.90 dB)
- Directional extraction with slope tracking (6.57 dB)
- Dual min/max extraction (6.87 dB)

**Conclusion**: Rule-based methods plateau at ~7 dB. Deep learning needed to reach 21 dB target.

## Code Organization

### `src/` - Core Processing Modules
Key files for understanding the signal extraction pipeline:

- **Grid Detection**:
  - `grid_detector_fixed.py`: FFT-based 1mm grid line detection
  - `grid_frequency_detector.py`: Frequency-domain grid analysis
  - `grid_rectification.py`: Warp images to align with grid

- **Signal Extraction**:
  - `ecg_extraction.py`: Main extraction logic
  - `signal_extractor.py`: Utilities for trace extraction
  - `waveform_detector.py`: Waveform-specific detection

- **Lead/Row Detection**:
  - `row_detection_waveform.py`: Segment image into 4 rows
  - `lead_detection_layout.py`: Detect individual lead regions using layout
  - `lead_detection_ocr.py`: OCR-based lead label detection

- **Preprocessing**:
  - `preprocessing.py`: Image preprocessing pipeline
  - `advanced_preprocessing.py`: Advanced image enhancement
  - `document_detector.py`: Detect document boundaries

- **Calibration**:
  - `baseline_detection.py`: Detect zero-voltage baseline
  - `calibration_pulse_detector.py`: Find calibration pulse for mV conversion

### `models/` - Deep Learning Training
- `stage0_train.py`: Keypoint detection network for rotation correction
- `models/` subdirectory: Saved model checkpoints

### `experiments/` - Exploration Scripts
Testing and analysis scripts for development. Common patterns:
- `test_*.py`: Test specific methods
- `debug_*.py`: Debug extraction issues
- `analyze_*.py`: Analyze performance across dataset

### `notebooks/` - Jupyter Notebooks
Exploratory analysis (currently empty, add .ipynb files here)

### `submissions/` - Competition Submissions
Generated submission files for Kaggle/PhysioNet

## Important Technical Details

### Data Paths
- Training data: `train/{patient_id}/{patient_id}-{version}.png`
- Ground truth: `train/{patient_id}/{patient_id}.csv`
- Test data: `test/{id}.png`

### Coordinate Systems
- Image origin: top-left (0, 0)
- Y increases downward
- Baseline detection returns Y-coordinates in pixels
- Conversion: `mV = (baseline_y - signal_y) / pixels_per_mv`

### Lead Layout (Critical for Extraction)
```
Row 0: I    aVR   V1   V4
Row 1: II   aVL   V2   V5
Row 2: III  aVF   V3   V6
Row 3: II (full-width rhythm strip, 10 seconds)
```
Rows 0-2 are 2.5 seconds each. Row 3 is the long Lead II rhythm strip.

### Calibration Strategy
1. Detect grid lines (horizontal and vertical)
2. Measure spacing → pixels per mm
3. Use standard ECG scaling (10 mm = 1 mV) → pixels per mV
4. Detect baseline (zero voltage line) for each row
5. Convert: `signal_mV = (baseline_y - trace_y) / pixels_per_mv`

### Winning Solution Insights
The competition leader uses hardcoded calibration values post-rectification:
- `mv_to_pixel = 78.3` (78.3 pixels = 1 mV)
- Zero baselines at specific Y-coordinates per row
- This approach requires Stage 1 (grid rectification) to work

## Common Development Patterns

### Loading Training Data
```python
patient_dir = Path('train/{patient_id}')
clean_img = cv2.imread(str(patient_dir / f'{patient_id}-0001.png'))
distorted_img = cv2.imread(str(patient_dir / f'{patient_id}-0003.png'))
ground_truth = pd.read_csv(patient_dir / f'{patient_id}.csv')
```

### Running the Metric
The evaluation metric is in `physionet-ecg-signal-extraction-metric.ipynb`. Key function:
```python
score(solution_df, submission_df, row_id_column_name='id')
```

### Image Preprocessing Flow
1. Load image (RGB PNG)
2. Convert to grayscale for analysis
3. Detect document boundaries (if needed)
4. Detect/correct rotation (Stage 0)
5. Detect grid lines
6. Rectify image (Stage 1)
7. Extract signals (Stage 2)

## Running with Virtual Environment

Always activate the virtual environment before running code:
```bash
source venv/bin/activate
python experiments/test_0003_image.py
```

Or use the venv Python directly:
```bash
./venv/bin/python experiments/test_0003_image.py
```

## Dependencies

Core libraries (see `requirements.txt`):
- `opencv-python`: Image processing
- `torch`/`torchvision`: Deep learning
- `numpy`/`scipy`: Numerical computing
- `pandas`: Data manipulation
- `matplotlib`: Visualization
- `scikit-image`: Additional image processing
- `tqdm`: Progress bars

## Files to Reference

- `COMPETITION_SUMMARY.md`: Detailed competition rules and data format
- `WINNING_SOLUTION_INSIGHTS.md`: Analysis of winning approach
- `README.md`: Project status and approach evolution
- `physionet-ecg-signal-extraction-metric.ipynb`: Official metric implementation
