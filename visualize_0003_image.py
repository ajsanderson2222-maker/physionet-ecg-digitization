#!/usr/bin/env python3
"""
Visualize the -0003 image to see what the trace actually looks like
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
print(f"Image: {img.shape[1]} x {img.shape[0]} pixels")

# Process to get Lead I
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)

px_per_mm = img.shape[1] / 280.0
row_0 = rows[0]
leads = split_row_into_leads(row_0, img, px_per_mm=px_per_mm)
lead_image = leads[0]['image']

print(f"Lead I: {lead_image.shape[1]} x {lead_image.shape[0]} pixels")

# Sample some pixels from what looks like the trace
# Let's sample from middle of the image
mid_y = lead_image.shape[0] // 2
sample_x = lead_image.shape[1] // 2

# Get a small region around the trace
region = lead_image[mid_y-50:mid_y+50, sample_x-50:sample_x+50]

# Find the darkest pixels (likely the trace)
b, g, r = region[:,:,0], region[:,:,1], region[:,:,2]
brightness = r.astype(np.int32) + g.astype(np.int32) + b.astype(np.int32)

# Get darkest 5% of pixels
threshold_brightness = np.percentile(brightness, 5)
dark_pixels = brightness <= threshold_brightness

if np.sum(dark_pixels) > 0:
    trace_r = r[dark_pixels]
    trace_g = g[dark_pixels]
    trace_b = b[dark_pixels]

    print(f"\nDarkest 5% of pixels in sample region (likely trace):")
    print(f"  R: [{trace_r.min()}, {trace_r.max()}], mean={trace_r.mean():.1f}")
    print(f"  G: [{trace_g.min()}, {trace_g.max()}], mean={trace_g.mean():.1f}")
    print(f"  B: [{trace_b.min()}, {trace_b.max()}], mean={trace_b.mean():.1f}")
    print(f"  RGB sum: mean={trace_r.mean() + trace_g.mean() + trace_b.mean():.1f}")

# Create visualization
fig, axes = plt.subplots(3, 2, figsize=(18, 16))

# Full image
ax = axes[0, 0]
ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax.set_title('Full Image -0003', fontweight='bold', fontsize=14)
ax.set_xlabel('X (pixels)')

# Full Lead I
ax = axes[0, 1]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.set_title(f'Lead I Extracted ({lead_image.shape[1]}x{lead_image.shape[0]})', fontweight='bold', fontsize=14)
ax.set_xlabel('X (pixels)')

# Zoomed in region (left side - start of trace)
zoom_start_x = 50
zoom_start_y = mid_y - 50
zoom_region = lead_image[zoom_start_y:zoom_start_y+100, zoom_start_x:zoom_start_x+100]

ax = axes[1, 0]
ax.imshow(cv2.cvtColor(zoom_region, cv2.COLOR_BGR2RGB))
ax.set_title('Zoom: Left side of trace (100x100)', fontweight='bold', fontsize=12)

# Zoomed in region (middle)
zoom_mid_x = lead_image.shape[1] // 2 - 50
zoom_mid_y = mid_y - 50
zoom_region_mid = lead_image[zoom_mid_y:zoom_mid_y+100, zoom_mid_x:zoom_mid_x+100]

ax = axes[1, 1]
ax.imshow(cv2.cvtColor(zoom_region_mid, cv2.COLOR_BGR2RGB))
ax.set_title('Zoom: Middle of trace (100x100)', fontweight='bold', fontsize=12)

# Show pixel intensity histograms
ax = axes[2, 0]
# Flatten the lead image
b_flat = lead_image[:,:,0].flatten()
g_flat = lead_image[:,:,1].flatten()
r_flat = lead_image[:,:,2].flatten()

ax.hist(r_flat, bins=50, alpha=0.5, label='Red', color='red', range=(0, 255))
ax.hist(g_flat, bins=50, alpha=0.5, label='Green', color='green', range=(0, 255))
ax.hist(b_flat, bins=50, alpha=0.5, label='Blue', color='blue', range=(0, 255))
ax.set_xlabel('Pixel Value')
ax.set_ylabel('Frequency')
ax.set_title('RGB Histograms (Full Lead I)', fontweight='bold', fontsize=12)
ax.legend()
ax.set_yscale('log')

# Show trace detection with different thresholds
ax = axes[2, 1]
ax.imshow(cv2.cvtColor(zoom_region_mid, cv2.COLOR_BGR2RGB), alpha=0.5)

# Overlay detected pixels with threshold < 40
b, g, r = zoom_region_mid[:,:,0], zoom_region_mid[:,:,1], zoom_region_mid[:,:,2]
mask_40 = ((r < 40) & (g < 40) & (b < 40))
mask_80 = ((r < 80) & (g < 80) & (b < 80))

# Show as overlay
overlay = np.zeros_like(zoom_region_mid)
overlay[mask_40] = [0, 255, 0]  # Green for threshold < 40
overlay[mask_80 & ~mask_40] = [255, 255, 0]  # Yellow for threshold < 80

ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), alpha=0.5)
ax.set_title(f'Detection: Green=<40 ({np.sum(mask_40)}px), Yellow=40-80 ({np.sum(mask_80 & ~mask_40)}px)',
             fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/visualize_0003_image.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/visualize_0003_image.png")
print("\nPlease look at the visualization to see the actual trace colors!")
