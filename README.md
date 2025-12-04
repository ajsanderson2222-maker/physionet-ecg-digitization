# PhysioNet ECG Image Digitization Challenge

Digitizing ECG signals from scanned paper ECG images using computer vision and deep learning.

## Competition Overview

- **Competition**: [George B. Moody PhysioNet Challenge 2024](https://moody-challenge.physionet.org/2024/)
- **Task**: Extract 12-lead ECG signals from scanned/photographed ECG paper printouts
- **Metric**: Signal-to-Noise Ratio (SNR) in dB
- **Current Leader**: 21 dB

## Problem Statement

Convert scanned ECG images (with rotation, perspective distortion, noise, borders) into clean digital signals that match the ground truth waveforms. Each image contains 4 rows of 3 leads each (12-lead ECG).

## Approach

### Current Status: Building 3-Stage CNN Pipeline

Inspired by the competition leader's approach, implementing a 3-stage pipeline:

#### **Stage 0: Rotation/Perspective Correction** ⏳ In Progress
- **Input**: Raw scanned ECG image (any orientation, perspective)
- **Network**: ResNet34 → Predicts 4 corner keypoints
- **Output**: Applies homography transformation to normalize the image
- **Training**: Distorted images (-0003, -0004, etc.) → Clean reference (-0001)

#### **Stage 1: Grid-Based Rectification** 📋 Planned
- **Input**: Normalized image from Stage 0
- **Network**: CNN predicts grid intersection points
- **Output**: Rectified image aligned to standard ECG grid
- **Purpose**: Precise alignment for signal extraction

#### **Stage 2: Direct Signal Extraction** 📋 Planned
- **Input**: Rectified image from Stage 1
- **Network**: CNN directly predicts Y-pixel position of trace at each X-position
- **Output**: 4 signal traces (one per row) → Convert to mV using calibration
- **Key**: Learns optimal signal extraction vs hand-crafted rules

### Previous Approaches (Rule-Based)

Explored various rule-based extraction methods before pivoting to CNN approach:

1. **Threshold-based detection** (6.90 dB on -0003)
   - Detect dark pixels (RGB < 90)
   - Aggregate per column (median/min/max)
   - Convert to mV using pixel calibration

2. **Directional extraction** (6.57 dB)
   - Use slope from previous columns to choose min/max
   - Failed due to circular dependency

3. **Dual extraction** (6.87 dB)
   - Extract both min AND max per column
   - Double sample rate but didn't improve SNR

4. **Lower thresholds** (6.90 dB best)
   - Tested thresholds 60-90, optimal was 90
   - Lower thresholds missed too much of the trace

**Conclusion**: Rule-based methods plateau at ~7 dB. CNN approach needed to reach 21 dB.

## Repository Structure

```
physionet-ecg-digitization/
├── README.md                          # This file
├── .gitignore
├── requirements.txt
├── data/
│   └── README.md                      # Data download instructions
├── notebooks/
│   └── (exploratory analysis)
├── src/
│   ├── advanced_preprocessing.py     # Image preprocessing
│   ├── grid_detector_fixed.py        # Grid detection (FFT-based)
│   ├── row_detection_waveform.py     # Row segmentation
│   ├── calibration_pulse_detector.py # Baseline detection
│   └── signal_extractor.py           # Signal extraction utilities
├── models/
│   ├── stage0_train.py               # Stage 0 CNN training
│   ├── stage1_train.py               # (TODO)
│   └── stage2_train.py               # (TODO)
├── experiments/
│   ├── test_0001_baseline.py         # Baseline extraction tests
│   ├── test_0003_*.py                # Various extraction experiments
│   └── results/                      # Experiment outputs
└── submissions/
    └── (competition submissions)
```

## Setup

### Prerequisites

```bash
python >= 3.8
pip install -r requirements.txt
```

### Data

Download competition data from PhysioNet:
- Place training data in `data/train/`
- Each patient has:
  - `{id}-0001.png` - Clean reference image
  - `{id}-0003.png` through `{id}-0012.png` - Distorted images
  - `{id}.csv` - Ground truth signal values

## Key Technical Details

### Image Characteristics

- **Resolution**: ~2000-3000 x 1500-2000 pixels
- **Format**: RGB PNG
- **Grid**: 1mm and 5mm grid lines
- **Standard**: 25 mm/s horizontal, 10 mm/mV vertical
- **Challenges**: Rotation, perspective, shadows, borders, varying contrast

### Calibration

- **Grid spacing**: ~39 pixels = 5mm → 7.8 px/mm
- **Vertical**: 10 mm = 1 mV → 78 pixels/mV
- **Horizontal**: 25 mm/s → 1025 Hz sampling at 25 mm/s

### Dataset Statistics

- **Training samples**: 977 patients × 8 distorted images = 7,816 pairs
- **Image sizes**: Variable (2000-3000px width)
- **Distortion types**: Rotation, perspective warp, shadows, borders

## Results

| Method | Image | SNR (dB) | Correlation | Notes |
|--------|-------|----------|-------------|-------|
| Baseline | -0001 | 13.60 | 0.78 | Clean reference image |
| Median (thresh=90) | -0003 | 6.90 | 0.51 | Simple aggregation |
| Directional | -0003 | 6.57 | 0.53 | Slope-based min/max |
| Dual extraction | -0003 | 6.87 | 0.53 | Both min+max per column |
| **Target (CNN)** | **-0003** | **21.00** | **?** | **Competition leader** |

## Running Experiments

### Test baseline extraction:
```bash
python experiments/test_0001_baseline.py
```

### Train Stage 0 (rotation correction):
```bash
python models/stage0_train.py
```

## References

- [Competition Website](https://moody-challenge.physionet.org/2024/)
- [Leader's Approach](physio-v2-2-public.ipynb) - 3-stage CNN pipeline

## License

Competition code for educational purposes.

## Author

Built for the PhysioNet ECG Digitization Challenge 2024.
