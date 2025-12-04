#!/usr/bin/env python3
"""
Analyze test images to understand what we need to predict
"""

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import os

print("="*60)
print("TEST SET ANALYSIS")
print("="*60)

# Load test metadata
test_meta = pd.read_csv("data/test.csv")
print(f"\nTest metadata shape: {test_meta.shape}")
print(f"Columns: {test_meta.columns.tolist()}")
print(f"\nFirst few rows:")
print(test_meta.head(15))

# Analyze what we need to predict
print(f"\nUnique test IDs: {test_meta['id'].nunique()}")
print(f"Unique leads: {test_meta['lead'].unique()}")
print(f"Total predictions needed: {len(test_meta)} rows")

# Check sampling frequencies and lengths
print(f"\nSampling frequencies:")
print(test_meta.groupby(['id', 'fs']).size())

print(f"\nRows per lead:")
print(test_meta.groupby('lead')['number_of_rows'].value_counts().sort_index())

# Load and display test images
test_images = []
for fname in os.listdir("data/test"):
    if fname.endswith(".png"):
        test_id = fname.replace(".png", "")
        img_path = f"data/test/{fname}"
        img = Image.open(img_path)
        test_images.append((test_id, img, img_path))

        print(f"\nTest image: {test_id}")
        print(f"  Size: {img.size}")
        print(f"  Mode: {img.mode}")
        print(f"  File size: {os.path.getsize(img_path) / 1024:.1f} KB")

# Visualize test images
n_test = len(test_images)
fig, axes = plt.subplots(n_test, 1, figsize=(15, 8 * n_test))

if n_test == 1:
    axes = [axes]

for idx, (test_id, img, img_path) in enumerate(test_images):
    axes[idx].imshow(img)
    axes[idx].set_title(f"Test ID: {test_id} | Size: {img.size} | Mode: {img.mode}")
    axes[idx].axis('off')

plt.tight_layout()
plt.savefig("data/test_images_analysis.png", dpi=100, bbox_inches='tight')
print(f"\nTest visualization saved to: data/test_images_analysis.png")

print("\n" + "="*60)
print("KEY INSIGHTS:")
print("="*60)

# Compare with sample submission
sample_sub = pd.read_parquet("data/sample_submission.parquet")
print(f"\nSample submission shape: {sample_sub.shape}")
print(f"Sample submission head:")
print(sample_sub.head(15))

# Parse submission format
sample_sub['record_id'] = sample_sub['id'].str.split('_').str[0]
sample_sub['timepoint'] = sample_sub['id'].str.split('_').str[1].astype(int)
sample_sub['lead'] = sample_sub['id'].str.split('_').str[2]

print(f"\nSubmission format breakdown:")
print(f"  Unique records: {sample_sub['record_id'].nunique()}")
print(f"  Time points per record per lead:")
for record_id in sample_sub['record_id'].unique():
    record_data = sample_sub[sample_sub['record_id'] == record_id]
    for lead in ['I', 'II']:  # Show just two examples
        lead_data = record_data[record_data['lead'] == lead]
        if len(lead_data) > 0:
            print(f"    {record_id} - {lead}: {len(lead_data)} samples")

print("\n✓ Test images appear to be similar format to training")
print("✓ Need to predict amplitude values for each timepoint/lead")
print("✓ Different leads have different lengths (match test.csv)")
