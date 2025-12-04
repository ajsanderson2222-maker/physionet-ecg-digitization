#!/usr/bin/env python3
"""
Quick data exploration script for ECG digitization competition
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Paths
IMG_PATH = "data/train/1006427285/1006427285-0001.png"
CSV_PATH = "data/train/1006427285/1006427285.csv"

# Load data
print("Loading ECG image...")
img = Image.open(IMG_PATH)
print(f"Image size: {img.size} (width x height)")
print(f"Image mode: {img.mode}")

print("\nLoading ground truth CSV...")
df = pd.read_csv(CSV_PATH)
print(f"CSV shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst few rows:\n{df.head()}")

# Get metadata
train_meta = pd.read_csv("data/train.csv")
record_meta = train_meta[train_meta['id'] == 1006427285]
print(f"\nRecord metadata:")
print(f"  Sampling frequency: {record_meta['fs'].values[0]} Hz")
print(f"  Signal length: {record_meta['sig_len'].values[0]} samples")

# Analyze lead lengths (count non-NaN values)
print(f"\nLead lengths (non-NaN samples):")
for lead in df.columns:
    non_nan_count = df[lead].notna().sum()
    print(f"  {lead}: {non_nan_count} samples")

# Visualize
fig, axes = plt.subplots(2, 1, figsize=(15, 10))

# Show image
axes[0].imshow(img)
axes[0].set_title(f"ECG Image (2200x1700 pixels)")
axes[0].axis('off')

# Plot Lead II (the longest lead - rhythm strip)
if 'II' in df.columns:
    lead_ii = df['II'].dropna()
    axes[1].plot(lead_ii.values, linewidth=0.8, color='blue')
    axes[1].set_title(f"Ground Truth - Lead II ({len(lead_ii)} samples)")
    axes[1].set_xlabel("Sample")
    axes[1].set_ylabel("Amplitude (mV)")
    axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("data/exploration_sample.png", dpi=150, bbox_inches='tight')
print(f"\nVisualization saved to: data/exploration_sample.png")

print("\n" + "="*50)
print("KEY FINDINGS:")
print("="*50)
print(f"✓ Image loaded successfully: {img.size}")
print(f"✓ Ground truth CSV shape: {df.shape}")
print(f"✓ Check the generated plot for visual inspection")
