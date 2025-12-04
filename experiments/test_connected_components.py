#!/usr/bin/env python3
"""
Use connected component analysis to filter text islands
Keep only the largest connected component (the main ECG trace)
Remove disconnected islands (text labels like "I", "II", noise)
"""

import sys
sys.path.insert(0, 'src')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import scipy.optimize
from scipy import interpolate
from advanced_preprocessing import preprocess_degraded_aggressive
from grid_detector_fixed import detect_grid_consistent
from row_detection_waveform import detect_ecg_rows_by_waveform
from lead_extractor import split_row_into_leads
from calibration_pulse_detector import extract_baseline_from_pulse
from signal_extractor import find_baseline


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    label_mean, pred_mean = np.mean(label_arr), np.mean(pred_arr)
    label_arr_centered = label_arr - label_mean
    pred_arr_centered = pred_arr - pred_mean
    correlation = scipy.signal.correlate(label_arr_centered, pred_arr_centered, mode='full')
    n_label, n_pred = np.size(label_arr), np.size(pred_arr)
    lags = scipy.signal.correlation_lags(n_label, n_pred, mode='full')
    valid_lags_mask = (lags >= -max_shift) & (lags <= max_shift)
    max_correlation = np.nanmax(correlation[valid_lags_mask])
    all_max_indices = np.flatnonzero(correlation == max_correlation)
    best_idx = min(all_max_indices, key=lambda i: abs(lags[i]))
    time_shift = lags[best_idx]
    start_padding_len = max(time_shift, 0)
    pred_slice_start = max(-time_shift, 0)
    pred_slice_end = min(n_label - time_shift, n_pred)
    end_padding_len = max(n_label - n_pred - time_shift, 0)
    aligned_pred = np.concatenate((np.full(start_padding_len, np.nan), pred_arr[pred_slice_start:pred_slice_end], np.full(end_padding_len, np.nan)))
    def objective_func(v_shift):
        return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)
    if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
        results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
        aligned_pred -= results.x
    return aligned_pred


def compute_snr(label: np.ndarray, prediction: np.ndarray, sampling_frequency: int = 1025) -> float:
    MAX_TIME_SHIFT, PERFECT_SCORE = 0.2, 1e6
    max_shift_samples = int(sampling_frequency * MAX_TIME_SHIFT)
    aligned_pred = align_signals(label, prediction, max_shift_samples)
    prediction = aligned_pred.copy()
    prediction[~np.isfinite(prediction)] = 0
    noise = label - prediction
    p_signal, p_noise = np.sum(label**2), np.sum(noise**2)
    if p_noise == 0:
        return PERFECT_SCORE
    return min((p_signal / p_noise), PERFECT_SCORE) if p_signal > 0 else 0


def extract_with_connected_components(lead_image: np.ndarray, baseline_y: float, connectivity: int = 8, apply_closing: bool = False):
    """
    Extract signal keeping only the largest connected component

    Args:
        lead_image: Lead image
        baseline_y: Baseline Y coordinate
        connectivity: 4 or 8 for connected component analysis
        apply_closing: Whether to apply morphological closing before component analysis
    """
    height, width = lead_image.shape[:2]

    # Create binary mask of all detected pixels
    b, g, r = lead_image[:,:,0], lead_image[:,:,1], lead_image[:,:,2]
    trace_mask = ((r < 40) & (g < 40) & (b < 40)).astype(np.uint8)

    total_pixels = np.sum(trace_mask)
    print(f"Detected {total_pixels} pixels with threshold < 40")

    # Optional: morphological closing to bridge small gaps
    if apply_closing:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        trace_mask = cv2.morphologyEx(trace_mask, cv2.MORPH_CLOSE, kernel)
        print(f"After morphological closing: {np.sum(trace_mask)} pixels")

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(trace_mask, connectivity=connectivity)

    print(f"Found {num_labels - 1} connected components (excluding background)")

    # stats columns: LEFT, TOP, WIDTH, HEIGHT, AREA
    # Sort by area (largest first), excluding background (label 0)
    component_areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
    component_areas.sort(key=lambda x: x[1], reverse=True)

    print(f"\nTop 5 components by area:")
    for i, (label_id, area) in enumerate(component_areas[:5]):
        left = stats[label_id, cv2.CC_STAT_LEFT]
        top = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]
        pct = 100 * area / total_pixels
        print(f"  {i+1}. Label {label_id}: {area} pixels ({pct:.1f}%), bbox=[{left},{top},{w},{h}]")

    # Keep only the largest component (the main trace)
    if len(component_areas) == 0:
        print("ERROR: No components found!")
        return np.zeros(width)

    largest_label = component_areas[0][0]
    largest_area = component_areas[0][1]
    filtered_mask = (labels == largest_label).astype(np.uint8)

    kept_pixels = np.sum(filtered_mask)
    removed_pixels = total_pixels - kept_pixels
    print(f"\nKept largest component: {kept_pixels} pixels ({100*kept_pixels/total_pixels:.1f}%)")
    print(f"Removed {removed_pixels} pixels from {len(component_areas)-1} smaller islands ({100*removed_pixels/total_pixels:.1f}%)")

    # Extract signal from filtered mask
    signal_trace = np.zeros(width)

    for col in range(width):
        col_mask = filtered_mask[:, col]
        if np.any(col_mask):
            positions = np.where(col_mask)[0]
            signal_y = np.median(positions)
            signal_trace[col] = baseline_y - signal_y
        else:
            signal_trace[col] = np.nan

    # Interpolate NaN values
    valid_mask = ~np.isnan(signal_trace)
    if np.sum(valid_mask) > 2:
        valid_indices = np.where(valid_mask)[0]
        signal_trace[~valid_mask] = np.interp(
            np.where(~valid_mask)[0],
            valid_indices,
            signal_trace[valid_mask]
        )
    else:
        signal_trace[np.isnan(signal_trace)] = 0.0

    return signal_trace, filtered_mask


# Load data
img = cv2.imread('data/train/1457768453/1457768453-0001.png')
img_preprocessed = preprocess_degraded_aggressive(img.copy(), debug=False)
grid_result = detect_grid_consistent(img_preprocessed, debug=False)
rows = detect_ecg_rows_by_waveform(img, grid_result, debug=False)
px_per_mm = 7.895
leads = split_row_into_leads(rows[0], img, px_per_mm=px_per_mm)
lead_image = leads[0]['image']
baseline_y = extract_baseline_from_pulse(lead_image)
if baseline_y < 0:
    baseline_y = find_baseline(lead_image)

# Load GT
df = pd.read_csv('data/train/1457768453/1457768453.csv')
target_samples = 2562
gt_signal = df['I'].dropna().values[:target_samples]

print("=" * 70)
print("CONNECTED COMPONENT ANALYSIS FOR TEXT FILTERING")
print("=" * 70)
print()

# Test different configurations
results = []

configs = [
    {'connectivity': 8, 'closing': False, 'name': '8-connected, no closing'},
    {'connectivity': 4, 'closing': False, 'name': '4-connected, no closing'},
    {'connectivity': 8, 'closing': True, 'name': '8-connected, with closing'},
    {'connectivity': 4, 'closing': True, 'name': '4-connected, with closing'},
]

for config in configs:
    print(f"\n{'='*70}")
    print(f"Testing: {config['name']}")
    print('='*70)

    signal_pixels, filtered_mask = extract_with_connected_components(
        lead_image, baseline_y,
        connectivity=config['connectivity'],
        apply_closing=config['closing']
    )

    # Convert to mV and resample
    px_per_mv = px_per_mm * 10
    signal_mv = signal_pixels / px_per_mv

    mm_per_pixel = 1.0 / px_per_mm
    mm_total = len(signal_mv) * mm_per_pixel
    seconds_total = mm_total / 25.0
    samples_from_image = int(seconds_total * 1025)

    x_old = np.linspace(0, 1, len(signal_mv))
    x_new = np.linspace(0, 1, samples_from_image)
    interp_func = interpolate.interp1d(x_old, signal_mv, kind='cubic', bounds_error=False, fill_value='extrapolate')
    signal_resampled = interp_func(x_new)

    if len(signal_resampled) < target_samples:
        signal_padded = np.pad(signal_resampled, (0, target_samples - len(signal_resampled)), mode='edge')
    else:
        signal_padded = signal_resampled[:target_samples]

    # Metrics
    corr = np.corrcoef(signal_padded, gt_signal)[0, 1]
    rmse = np.sqrt(np.mean((signal_padded - gt_signal) ** 2))
    snr = compute_snr(gt_signal, signal_padded, 1025)
    snr_db = 10 * np.log10(snr) if snr > 0 else -384

    results.append({
        'name': config['name'],
        'snr_db': snr_db,
        'corr': corr,
        'rmse': rmse
    })

    print(f"\nSNR: {snr_db:.2f} dB, Corr: {corr:.4f}, RMSE: {rmse:.4f} mV")

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"{'Configuration':<35} {'SNR (dB)':<12} {'Correlation':<12} {'RMSE (mV)'}")
print("-" * 75)
for r in results:
    print(f"{r['name']:<35} {r['snr_db']:<12.2f} {r['corr']:<12.4f} {r['rmse']:.4f}")

print()
print(f"Baseline (current >20 pixel filter): 13.60 dB")

# Find best
best = max(results, key=lambda x: x['snr_db'])
print(f"\nBest: {best['name']} → SNR={best['snr_db']:.2f} dB")
if best['snr_db'] > 13.60:
    print(f"✓ IMPROVEMENT: +{best['snr_db'] - 13.60:.2f} dB")
else:
    print(f"✗ No improvement: {best['snr_db'] - 13.60:.2f} dB")

# Visualize the best result
print("\nCreating visualization...")
best_config = configs[results.index(best)]
signal_pixels, filtered_mask = extract_with_connected_components(
    lead_image, baseline_y,
    connectivity=best_config['connectivity'],
    apply_closing=best_config['closing']
)

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# Original image
ax = axes[0]
ax.imshow(cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB))
ax.axhline(baseline_y, color='red', linewidth=2, linestyle='--', label='Baseline')
ax.set_title('Original Lead I Image', fontweight='bold', fontsize=14)
ax.legend()
ax.set_xlabel('X (pixels)')

# Filtered mask (show what we kept)
ax = axes[1]
# Show original in gray, kept pixels in green, removed pixels in red
display_img = cv2.cvtColor(lead_image, cv2.COLOR_BGR2RGB).copy()
b, g, r = lead_image[:,:,0], lead_image[:,:,1], lead_image[:,:,2]
original_mask = ((r < 40) & (g < 40) & (b < 40))

# Overlay: kept = green, removed = red
overlay = display_img.copy()
overlay[filtered_mask.astype(bool)] = [0, 255, 0]  # Green for kept
overlay[original_mask & ~filtered_mask.astype(bool)] = [255, 0, 0]  # Red for removed

# Blend
alpha = 0.4
display_img = cv2.addWeighted(display_img, 1-alpha, overlay, alpha, 0)

ax.imshow(display_img)
ax.axhline(baseline_y, color='yellow', linewidth=2, linestyle='--', label='Baseline')
ax.set_title(f'Connected Component Filter (Green=Kept, Red=Removed Islands) | SNR={best["snr_db"]:.2f} dB',
             fontweight='bold', fontsize=14)
ax.legend()
ax.set_xlabel('X (pixels)')

plt.tight_layout()
plt.savefig('outputs/connected_components_filtering.png', dpi=150, bbox_inches='tight')
print("Saved: outputs/connected_components_filtering.png")
