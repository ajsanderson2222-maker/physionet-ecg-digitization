# Data Directory

Download the PhysioNet ECG Digitization Challenge data and place it here.

## Structure

```
data/
├── train/
│   ├── {patient_id}/
│   │   ├── {patient_id}-0001.png  # Clean reference
│   │   ├── {patient_id}-0003.png  # Distorted version 1
│   │   ├── {patient_id}-0004.png  # Distorted version 2
│   │   ├── ...
│   │   └── {patient_id}.csv       # Ground truth signals
│   └── ...
└── test/
    └── (test images for submission)
```

## Download

1. Visit: https://moody-challenge.physionet.org/2024/
2. Register for the competition
3. Download training and test datasets
4. Extract to this directory

## Data Format

### Images
- **Format**: PNG, RGB
- **Resolution**: ~2000-3000 x 1500-2000 pixels
- **Naming**: `{patient_id}-{version}.png`
  - `-0001`: Clean reference scan
  - `-0003` through `-0012`: Various distortions (rotation, perspective, shadows, borders)

### CSV Ground Truth
- **Columns**: 12 leads (I, II, III, aVR, aVL, aVF, V1-V6)
- **Sampling**: 1025 Hz
- **Units**: mV (millivolts)
- **Rows**: Variable length depending on ECG duration

## Dataset Statistics

- **Training patients**: 977
- **Images per patient**: 1 clean + 8 distorted = 9 total
- **Total training pairs**: 7,816 (distorted → clean)
