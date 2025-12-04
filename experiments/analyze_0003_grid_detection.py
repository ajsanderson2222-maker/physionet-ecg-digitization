#!/usr/bin/env python3
"""
Analyze grid detection on -0003 image
Show FFT and detected grid lines
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent

# Load image
img = cv2.imread('data/train/1457768453/1457768453-0003.png')
print(f"Image: {img.shape[1]} x {img.shape[0]} pixels")

# Preprocess
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)

# Detect grid with detailed analysis
print("\nDetecting grid...")

# Run the actual grid detection
grid_result = detect_grid_consistent(img_preprocessed, debug=False)

print(f"Grid result: {grid_result}")

# Manual FFT analysis to show what's happening
gray = cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2GRAY)

# Project vertically (sum along rows) and horizontally (sum along columns)
vertical_projection = np.sum(gray, axis=0)  # Sum each column
horizontal_projection = np.sum(gray, axis=1)  # Sum each row

# FFT of projections
vertical_fft = np.fft.fft(vertical_projection)
horizontal_fft = np.fft.fft(horizontal_projection)

# Frequency bins
freqs_vertical = np.fft.fftfreq(len(vertical_projection))
freqs_horizontal = np.fft.fftfreq(len(horizontal_projection))

# Magnitude spectrum
mag_vertical = np.abs(vertical_fft)
mag_horizontal = np.abs(horizontal_fft)

# Find dominant frequencies (excluding DC component)
# Only look at positive frequencies
positive_freqs_v = freqs_vertical[1:len(freqs_vertical)//2]
positive_mag_v = mag_vertical[1:len(mag_vertical)//2]

positive_freqs_h = freqs_horizontal[1:len(freqs_horizontal)//2]
positive_mag_h = mag_horizontal[1:len(mag_horizontal)//2]

# Find peaks
peak_idx_v = np.argmax(positive_mag_v)
peak_freq_v = positive_freqs_v[peak_idx_v]
grid_spacing_v = 1.0 / peak_freq_v if peak_freq_v > 0 else 0

peak_idx_h = np.argmax(positive_mag_h)
peak_freq_h = positive_freqs_h[peak_idx_h]
grid_spacing_h = 1.0 / peak_freq_h if peak_freq_h > 0 else 0

print(f"\nFFT Analysis:")
print(f"  Vertical (columns):")
print(f"    Peak frequency: {peak_freq_v:.6f} cycles/pixel")
print(f"    Grid spacing: {grid_spacing_v:.2f} pixels")
print(f"  Horizontal (rows):")
print(f"    Peak frequency: {peak_freq_h:.6f} cycles/pixel")
print(f"    Grid spacing: {grid_spacing_h:.2f} pixels")

# Detect actual grid lines using edge detection
edges = cv2.Canny(img_preprocessed, 50, 150)

# Hough line detection for vertical and horizontal lines
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)

vertical_lines = []
horizontal_lines = []

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

        # Vertical lines (angle close to 90 degrees)
        if 85 <= angle <= 95:
            vertical_lines.append((x1, y1, x2, y2))
        # Horizontal lines (angle close to 0 or 180)
        elif angle <= 5 or angle >= 175:
            horizontal_lines.append((x1, y1, x2, y2))

print(f"\nHough line detection:")
print(f"  Vertical lines: {len(vertical_lines)}")
print(f"  Horizontal lines: {len(horizontal_lines)}")

# Find the farthest left vertical line
if len(vertical_lines) > 0:
    leftmost_x = min([min(x1, x2) for x1, y1, x2, y2 in vertical_lines])
    print(f"  Farthest left vertical line: x = {leftmost_x}")
else:
    leftmost_x = 0
    print(f"  No vertical lines detected!")

# Create visualization
fig = plt.figure(figsize=(20, 14))

# Original image with detected lines
ax1 = plt.subplot(3, 2, 1)
img_display = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
# Draw vertical lines in red
for x1, y1, x2, y2 in vertical_lines[:50]:  # Limit to first 50
    cv2.line(img_display, (x1, y1), (x2, y2), (255, 0, 0), 2)
# Draw horizontal lines in blue
for x1, y1, x2, y2 in horizontal_lines[:50]:
    cv2.line(img_display, (x1, y1), (x2, y2), (0, 0, 255), 2)
# Draw leftmost line in green
if leftmost_x > 0:
    cv2.line(img_display, (leftmost_x, 0), (leftmost_x, img.shape[0]), (0, 255, 0), 4)
ax1.imshow(img_display)
ax1.set_title(f'Image with detected grid lines\nGreen = Farthest left (x={leftmost_x})', fontweight='bold')
ax1.set_xlabel('X (pixels)')

# Preprocessed image
ax2 = plt.subplot(3, 2, 2)
ax2.imshow(cv2.cvtColor(img_preprocessed, cv2.COLOR_BGR2RGB))
ax2.set_title('Preprocessed Image', fontweight='bold')
ax2.set_xlabel('X (pixels)')

# Vertical projection
ax3 = plt.subplot(3, 2, 3)
ax3.plot(vertical_projection)
ax3.set_title('Vertical Projection (sum of columns)', fontweight='bold')
ax3.set_xlabel('X (pixels)')
ax3.set_ylabel('Sum of pixel intensities')
ax3.grid(True, alpha=0.3)
if leftmost_x > 0:
    ax3.axvline(leftmost_x, color='green', linewidth=2, label=f'Leftmost grid x={leftmost_x}')
    ax3.legend()

# Horizontal projection
ax4 = plt.subplot(3, 2, 4)
ax4.plot(horizontal_projection)
ax4.set_title('Horizontal Projection (sum of rows)', fontweight='bold')
ax4.set_xlabel('Y (pixels)')
ax4.set_ylabel('Sum of pixel intensities')
ax4.grid(True, alpha=0.3)

# FFT magnitude - vertical
ax5 = plt.subplot(3, 2, 5)
# Only plot positive frequencies up to Nyquist
ax5.plot(positive_freqs_v, positive_mag_v)
ax5.axvline(peak_freq_v, color='red', linestyle='--', linewidth=2,
            label=f'Peak: {peak_freq_v:.4f} → {grid_spacing_v:.1f}px spacing')
ax5.set_title('FFT Magnitude - Vertical (columns)', fontweight='bold')
ax5.set_xlabel('Frequency (cycles/pixel)')
ax5.set_ylabel('Magnitude')
ax5.set_xlim(0, 0.1)  # Focus on low frequencies where grid pattern is
ax5.grid(True, alpha=0.3)
ax5.legend()

# FFT magnitude - horizontal
ax6 = plt.subplot(3, 2, 6)
ax6.plot(positive_freqs_h, positive_mag_h)
ax6.axvline(peak_freq_h, color='red', linestyle='--', linewidth=2,
            label=f'Peak: {peak_freq_h:.4f} → {grid_spacing_h:.1f}px spacing')
ax6.set_title('FFT Magnitude - Horizontal (rows)', fontweight='bold')
ax6.set_xlabel('Frequency (cycles/pixel)')
ax6.set_ylabel('Magnitude')
ax6.set_xlim(0, 0.1)
ax6.grid(True, alpha=0.3)
ax6.legend()

plt.tight_layout()
plt.savefig('outputs/analyze_0003_grid_detection.png', dpi=150, bbox_inches='tight')
print("\nSaved: outputs/analyze_0003_grid_detection.png")

# Compare to -0001 image
print("\n" + "="*70)
print("Comparison with -0001 image:")
print("="*70)
img_0001 = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_0001_preprocessed = preprocess_degraded_aggressive(img_0001.copy(), debug=False)
edges_0001 = cv2.Canny(img_0001_preprocessed, 50, 150)
lines_0001 = cv2.HoughLinesP(edges_0001, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)

vertical_lines_0001 = []
if lines_0001 is not None:
    for line in lines_0001:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 85 <= angle <= 95:
            vertical_lines_0001.append((x1, y1, x2, y2))

if len(vertical_lines_0001) > 0:
    leftmost_x_0001 = min([min(x1, x2) for x1, y1, x2, y2 in vertical_lines_0001])
    print(f"-0001 farthest left vertical line: x = {leftmost_x_0001}")
else:
    leftmost_x_0001 = 0
    print(f"-0001 no vertical lines detected")

print(f"\n-0003 leftmost x: {leftmost_x} (image width: {img.shape[1]})")
print(f"-0001 leftmost x: {leftmost_x_0001} (image width: {img_0001.shape[1]})")
print(f"\nDifference: {leftmost_x - leftmost_x_0001} pixels")
print(f"-0003 has {leftmost_x - leftmost_x_0001} pixels more border on the left")
