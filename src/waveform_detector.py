"""
Detect actual waveform locations on ECG images
Finds where the signals are, rather than splitting evenly
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal, ndimage


def mask_grid_lines(image: np.ndarray, grid_result: Optional[dict] = None,
                    line_thickness: int = 2) -> np.ndarray:
    """
    Mask out grid lines from image to isolate waveforms
    
    Args:
        image: ECG image
        grid_result: Grid detection result with 'h_lines' and 'v_lines' keys
        line_thickness: Thickness of mask around each grid line (pixels)
    
    Returns:
        Image with grid lines masked (set to white/background)
    """
    if len(image.shape) == 3:
        masked = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        masked = image.copy()
        gray = image.copy()
    
    height, width = gray.shape[:2]
    
    # If no grid result provided, return original
    if grid_result is None:
        return masked
    
    # Get grid lines
    h_lines = grid_result.get('h_lines', [])
    v_lines = grid_result.get('v_lines', [])
    
    if len(h_lines) == 0 and len(v_lines) == 0:
        return masked
    
    # Create mask for grid lines
    mask = np.ones((height, width), dtype=np.uint8) * 255
    
    # Mask horizontal lines
    for h_line in h_lines:
        y = int(round(h_line))
        y_start = max(0, y - line_thickness)
        y_end = min(height, y + line_thickness + 1)
        mask[y_start:y_end, :] = 0
    
    # Mask vertical lines
    for v_line in v_lines:
        x = int(round(v_line))
        x_start = max(0, x - line_thickness)
        x_end = min(width, x + line_thickness + 1)
        mask[:, x_start:x_end] = 0
    
    # Inpaint the masked regions (fill with surrounding pixels)
    if len(image.shape) == 3:
        # For color images, inpaint each channel
        for c in range(3):
            masked[:, :, c] = cv2.inpaint(masked[:, :, c], mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    else:
        # For grayscale
        masked = cv2.inpaint(masked, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    
    return masked


def compute_horizontal_projection(image: np.ndarray, threshold: int = 200) -> np.ndarray:
    """
    Compute horizontal projection (sum of dark pixels per row)
    ECG signals create peaks in the projection
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Create binary mask of dark pixels (ECG signal)
    dark_mask = gray < threshold
    
    # Sum across columns (horizontal projection)
    projection = np.sum(dark_mask, axis=1)
    
    return projection


def detect_waveform_regions(image: np.ndarray,
                            expected_num_waveforms: int = 4,
                            grid_result: Optional[dict] = None,
                            debug: bool = False) -> List[Tuple[int, int]]:
    """
    Detect actual waveform regions by finding areas with high signal density
    
    Strategy:
    1. Mask out grid lines to reduce noise
    2. Compute horizontal projection
    3. Find peaks (high signal density = waveforms)
    4. Group peaks into waveform regions
    5. Return the 4 main waveform regions
    
    Args:
        image: ECG image
        expected_num_waveforms: Expected number of waveforms (default 4)
        grid_result: Grid detection result (for masking grid lines)
        debug: Print debug info
    
    Returns:
        List of (start_y, end_y) tuples for each waveform region
    """
    height, width = image.shape[:2]
    
    if debug:
        print("="*60)
        print("DETECTING WAVEFORM REGIONS")
        print("="*60)
        print(f"  Image: {width}×{height}")
    
    # Mask grid lines if grid result is available
    # But check if masking removes too much signal
    if grid_result is not None:
        if debug:
            print("  Masking grid lines to isolate waveforms...")
        image_masked = mask_grid_lines(image, grid_result, line_thickness=2)
        
        # Check if masking removed too much signal
        if len(image.shape) == 3:
            gray_original = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray_masked = cv2.cvtColor(image_masked, cv2.COLOR_BGR2GRAY)
        else:
            gray_original = image
            gray_masked = image_masked
        
        # Check if masked image has significantly less dark pixels
        dark_original = np.sum(gray_original < 200)
        dark_masked = np.sum(gray_masked < 200)
        
        if dark_masked < dark_original * 0.3:  # Less than 30% of original dark pixels
            if debug:
                print(f"  ⚠ Masking removed too much signal ({dark_masked}/{dark_original} dark pixels), using original")
            image_masked = image
    else:
        image_masked = image
    
    # Compute horizontal projection on masked image
    projection = compute_horizontal_projection(image_masked, threshold=200)
    
    # If projection is flat (no variation), try adaptive threshold
    if projection.std() < 10:
        if debug:
            print(f"  ⚠ Projection is flat (std={projection.std():.1f}), trying adaptive threshold...")
        # Use percentile-based threshold
        if len(image_masked.shape) == 3:
            gray = cv2.cvtColor(image_masked, cv2.COLOR_BGR2GRAY)
        else:
            gray = image_masked
        threshold_adaptive = max(50, int(np.percentile(gray, 30)))  # 30th percentile, min 50
        projection = compute_horizontal_projection(image_masked, threshold=threshold_adaptive)
        if debug:
            print(f"  Using adaptive threshold: {threshold_adaptive}, new std: {projection.std():.1f}")
    
    # Smooth projection to reduce noise
    window_size = min(51, height // 20)
    if window_size % 2 == 0:
        window_size += 1
    if window_size >= 3:
        projection_smooth = signal.savgol_filter(projection, window_size, polyorder=2)
    else:
        projection_smooth = projection
    
    # Normalize projection (0 to 1)
    if np.max(projection_smooth) > 0:
        projection_norm = projection_smooth / np.max(projection_smooth)
    else:
        projection_norm = projection_smooth
    
    if debug:
        print(f"  Projection range: [{np.min(projection_smooth):.0f}, {np.max(projection_smooth):.0f}]")
        print(f"  Mean: {np.mean(projection_smooth):.0f}, Std: {np.std(projection_smooth):.0f}")
    
    # Find header boundary (skip top portion with text/metadata)
    header_threshold = np.max(projection_smooth) * 0.1
    header_start = None
    for i in range(height // 10, height // 2):
        if projection_smooth[i] > header_threshold:
            header_start = i
            break
    
    if header_start is None:
        header_start = height // 10
    
    # Find rhythm strip boundary (bottom portion)
    # For clean images, we want to include all 4 waveforms fully
    # Look for where signal ends, but don't cut off too early
    rhythm_start = None
    for i in range(height - 50, int(height * 0.70), -1):  # Look in bottom 30% of image
        if projection_smooth[i] > header_threshold:
            rhythm_start = i
            break
    
    if rhythm_start is None:
        rhythm_start = int(height * 0.95)  # Use 95% of image to ensure 4th waveform is fully captured
    else:
        # Add buffer to ensure we don't cut off the 4th waveform
        rhythm_start = min(height - 20, rhythm_start + 100)  # 100px buffer
    
    # Focus on main region (between header and rhythm strip)
    main_region_start = header_start
    main_region_end = rhythm_start
    main_projection = projection_smooth[main_region_start:main_region_end]
    main_projection_norm = projection_norm[main_region_start:main_region_end]
    
    if debug:
        print(f"  Main region: [{main_region_start}, {main_region_end}], height={main_region_end-main_region_start}")
    
    if len(main_projection) < 40:
        if debug:
            print("  Not enough data")
        return []
    
    # Strategy: Detect waveform regions directly by finding areas with consistently high signal
    # For clean images, waveforms are clearly visible as regions with high signal density
    
    projection_mean = np.mean(main_projection)
    projection_std = np.std(main_projection)
    projection_max = np.max(main_projection)
    projection_min = np.min(main_projection)
    projection_range = projection_max - projection_min
    
    if debug:
        print(f"  Projection stats: mean={projection_mean:.0f}, std={projection_std:.0f}, max={projection_max:.0f}, range={projection_range:.0f}")
    
    # Strategy: Find peaks in projection (waveform centers), then expand to full waveform extent
    # For clean images, peaks are clearly visible and represent waveform centers
    
    # Find peaks (waveform centers)
    # For clean images, peaks should be clearly visible
    # Use more lenient parameters to ensure we find all 4 peaks
    prominence_peak = max(projection_std * 0.3, projection_range * 0.15)
    min_distance_peak = len(main_projection) // (expected_num_waveforms + 2)  # Smaller distance to find more peaks
    
    peaks, peak_properties = signal.find_peaks(
        main_projection,
        prominence=prominence_peak,
        distance=max(15, min_distance_peak),  # More lenient distance
        width=3  # Smaller width requirement
    )
    
    # If we didn't find enough peaks, try with even lower prominence
    if len(peaks) < expected_num_waveforms:
        if debug:
            print(f"  Only found {len(peaks)} peaks, trying with lower prominence...")
        prominence_peak_low = max(projection_std * 0.15, projection_range * 0.08)
        peaks_low, peak_properties_low = signal.find_peaks(
            main_projection,
            prominence=prominence_peak_low,
            distance=max(10, min_distance_peak // 2),
            width=2
        )
        if len(peaks_low) >= len(peaks):  # Use if we found same or more
            peaks = peaks_low
            peak_properties = peak_properties_low
            if debug:
                print(f"  Found {len(peaks)} peaks with lower prominence")
    
    if debug:
        print(f"  Found {len(peaks)} peaks (waveform centers)")
        if len(peaks) > 0:
            peak_positions = peaks + main_region_start
            print(f"  Peak positions: {[f'{p:.1f}' for p in peak_positions]}")
    
    if len(peaks) == 0:
        if debug:
            print("  No peaks found")
        return []
    
    # If we found more peaks than expected, select the 4 most evenly spaced ones FIRST
    # This prevents false peaks from splitting waveforms
    if len(peaks) > expected_num_waveforms:
        if debug:
            print(f"  Found {len(peaks)} peaks, selecting {expected_num_waveforms} most evenly spaced")
        
        # Strategy: Find peaks closest to ideal evenly-spaced positions
        # This ensures we get the 4 main waveform rows, not false peaks
        
        # Calculate ideal positions for 4 evenly spaced waveforms
        ideal_spacing = len(main_projection) / expected_num_waveforms
        ideal_positions = [ideal_spacing * (i + 0.5) for i in range(expected_num_waveforms)]
        
        if debug:
            print(f"  Ideal peak positions: {[f'{p+main_region_start:.1f}' for p in ideal_positions]}")
        
        # Find peaks closest to ideal positions
        selected_peaks = []
        used_indices = set()
        
        for ideal_pos in ideal_positions:
            best_idx = None
            best_dist = float('inf')
            
            for idx, peak in enumerate(peaks):
                if idx not in used_indices:
                    dist = abs(peak - ideal_pos)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            
            if best_idx is not None:
                selected_peaks.append(peaks[best_idx])
                used_indices.add(best_idx)
        
        # Sort selected peaks
        selected_peaks = sorted(selected_peaks)
        
        if len(selected_peaks) == expected_num_waveforms:
            peaks = selected_peaks
            if debug:
                print(f"  Selected peaks closest to ideal: {[f'{p+main_region_start:.1f}' for p in peaks]}")
        else:
            # Fallback: use evenly spaced indices
            indices = np.linspace(0, len(peaks) - 1, expected_num_waveforms, dtype=int)
            peaks = sorted([peaks[i] for i in indices])
            if debug:
                print(f"  Fallback: Selected evenly spaced peaks: {[f'{p+main_region_start:.1f}' for p in peaks]}")
    
    # Now create waveform regions from the selected peaks
    # Strategy: Create uniform regions centered on peaks for better uniformity on degraded images
    waveform_regions = []
    
    # Calculate boundaries as midpoints between peaks
    # But ensure regions are more uniform in size
    boundaries = []
    
    # Start boundary: midpoint between start and first peak, or just before first peak
    if len(peaks) > 0:
        # Don't start at 0 - start closer to first peak for better uniformity
        first_peak = peaks[0]
        # Start at a reasonable distance before first peak (about 1/4 of average spacing)
        if len(peaks) > 1:
            avg_spacing = np.mean(np.diff(peaks))
            start_offset = min(avg_spacing // 4, first_peak // 2)
        else:
            start_offset = first_peak // 2
        boundaries.append(max(0, first_peak - start_offset))
    else:
        boundaries.append(0)
    
    # Middle boundaries: midpoints between peaks
    for i in range(len(peaks) - 1):
        midpoint = (peaks[i] + peaks[i+1]) // 2
        boundaries.append(midpoint)
    
    # End boundary: extend past last peak
    if len(peaks) > 0:
        last_peak = peaks[-1]
        # Extend by similar amount as start offset for symmetry
        if len(peaks) > 1:
            avg_spacing = np.mean(np.diff(peaks))
            end_offset = min(avg_spacing // 4, (len(main_projection) - last_peak) // 2)
        else:
            end_offset = (len(main_projection) - last_peak) // 2
        boundaries.append(min(len(main_projection), last_peak + end_offset))
    else:
        boundaries.append(len(main_projection))
    
    # Create regions from boundaries
    for i in range(len(boundaries) - 1):
        start_idx = boundaries[i]
        end_idx = boundaries[i+1]
        
        # Convert back to image coordinates
        waveform_start = start_idx + main_region_start
        waveform_end = end_idx + main_region_start
        
        waveform_regions.append((waveform_start, waveform_end))
    
    # Check uniformity and adjust if needed
    region_heights = [end - start for start, end in waveform_regions]
    if len(region_heights) > 1:
        height_cv = np.std(region_heights) / np.mean(region_heights)
        
        if debug:
            print(f"  Region heights CV: {height_cv:.3f}")
        
        # If CV > 0.35, regions are too non-uniform - use uniform spacing
        # Lower threshold for degraded images which often have non-uniform regions
        if height_cv > 0.35:
            if debug:
                print(f"  ⚠ Regions too non-uniform (CV={height_cv:.3f}), using uniform spacing...")
            
            # Use simple uniform division of main region
            target_height = len(main_projection) / expected_num_waveforms
            
            # Create uniform boundaries
            boundaries_uniform = [0]
            for i in range(1, expected_num_waveforms):
                boundary = int(i * target_height)
                boundaries_uniform.append(boundary)
            boundaries_uniform.append(len(main_projection))
            
            # Recreate regions with uniform boundaries
            waveform_regions = []
            for i in range(len(boundaries_uniform) - 1):
                start_idx = boundaries_uniform[i]
                end_idx = boundaries_uniform[i+1]
                waveform_start = start_idx + main_region_start
                waveform_end = end_idx + main_region_start
                waveform_regions.append((waveform_start, waveform_end))
            
            if debug:
                new_heights = [end - start for start, end in waveform_regions]
                new_cv = np.std(new_heights) / np.mean(new_heights) if np.mean(new_heights) > 0 else float('inf')
                print(f"  ✓ Adjusted to uniform spacing: CV={new_cv:.3f}")
    
    # Sort regions by start position
    waveform_regions = sorted(waveform_regions, key=lambda x: x[0])
    
    if debug:
        print(f"  Detected {len(waveform_regions)} waveform regions:")
        for i, (start, end) in enumerate(waveform_regions):
            print(f"    Waveform {i}: y=[{start}, {end}], height={end-start}px")
    
    # If we still have more regions than expected, select the ones that create most uniform spacing
    if len(waveform_regions) > expected_num_waveforms:
        if debug:
            print(f"  Found {len(waveform_regions)} waveforms, selecting {expected_num_waveforms} for uniform spacing")
        
        # Calculate center of each waveform region
        waveform_centers = [(start + end) / 2 for start, end in waveform_regions]
        
        # Try all combinations to find the 4 that create most uniform spacing
        from itertools import combinations
        best_regions = None
        best_cv = float('inf')
        
        for combo in combinations(range(len(waveform_regions)), expected_num_waveforms):
            selected_regions = sorted([waveform_regions[i] for i in combo], key=lambda x: x[0])
            selected_centers = sorted([waveform_centers[i] for i in combo])
            
            # Calculate spacing between selected waveforms
            spacings = []
            spacings.append(selected_centers[0] - main_region_start)  # First gap
            for i in range(len(selected_centers) - 1):
                spacings.append(selected_centers[i+1] - selected_centers[i])
            spacings.append(main_region_end - selected_centers[-1])  # Last gap
            
            if len(spacings) == expected_num_waveforms:
                spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else float('inf')
                if spacing_cv < best_cv:
                    best_cv = spacing_cv
                    best_regions = selected_regions
        
        if best_regions is not None:
            waveform_regions = best_regions
            if debug:
                print(f"  Selected {len(waveform_regions)} waveforms with CV={best_cv:.3f}")
        else:
            # Fallback: take first N regions (they're already sorted)
            waveform_regions = waveform_regions[:expected_num_waveforms]
            if debug:
                print(f"  Fallback: Selected first {expected_num_waveforms} waveforms")
        
        # Always ensure last region extends to end (don't cut off 4th waveform)
        if len(waveform_regions) > 0:
            last_start, last_end = waveform_regions[-1]
            waveform_regions[-1] = (last_start, main_region_end)
            if debug:
                print(f"  Extended last waveform to end: y=[{last_start}, {main_region_end}]")
    
    # Sort by start position
    waveform_regions = sorted(waveform_regions, key=lambda x: x[0])
    
    if debug:
        print(f"  Detected {len(waveform_regions)} waveform regions:")
        for i, (start, end) in enumerate(waveform_regions):
            print(f"    Waveform {i}: y=[{start}, {end}], height={end-start}px")
    
    # If we found more than expected, select the ones that create most uniform spacing
    if len(waveform_regions) > expected_num_waveforms:
        if debug:
            print(f"  Found {len(waveform_regions)} waveforms, selecting {expected_num_waveforms} for uniform spacing")
        
        # Calculate center of each waveform region
        waveform_centers = [(start + end) / 2 for start, end in waveform_regions]
        
        # Try all combinations to find the 4 that create most uniform spacing
        from itertools import combinations
        best_regions = None
        best_cv = float('inf')
        
        for combo in combinations(range(len(waveform_regions)), expected_num_waveforms):
            selected_centers = sorted([waveform_centers[i] for i in combo])
            selected_regions = sorted([waveform_regions[i] for i in combo], key=lambda x: x[0])
            
            # Calculate spacing between selected waveforms
            spacings = []
            for i in range(len(selected_centers) - 1):
                spacings.append(selected_centers[i+1] - selected_centers[i])
            
            if len(spacings) > 0:
                spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else float('inf')
                if spacing_cv < best_cv:
                    best_cv = spacing_cv
                    best_regions = selected_regions
        
        if best_regions is not None:
            waveform_regions = best_regions
            if debug:
                print(f"  Selected {len(waveform_regions)} waveforms with CV={best_cv:.3f}")
        else:
            # Fallback: select by strength
            region_strengths = []
            for start, end in waveform_regions:
                start_idx = start - main_region_start
                end_idx = end - main_region_start
                strength = np.sum(main_projection[start_idx:end_idx])
                region_strengths.append((strength, (start, end)))
            
            region_strengths.sort(key=lambda x: -x[0])
            waveform_regions = [reg for _, reg in region_strengths[:expected_num_waveforms]]
            waveform_regions = sorted(waveform_regions, key=lambda x: x[0])
            if debug:
                print(f"  Fallback: Selected top {expected_num_waveforms} waveforms by strength")
    
    # If we found fewer than expected, try to split large regions
    if len(waveform_regions) < expected_num_waveforms:
        if debug:
            print(f"  Found {len(waveform_regions)} waveforms, expected {expected_num_waveforms}")
        # Try to find additional waveforms by looking for local maxima in remaining areas
        # This is a fallback - ideally we should find all waveforms
    
    return waveform_regions


def waveform_regions_to_boundaries(waveform_regions: List[Tuple[int, int]],
                                   image_height: int,
                                   expected_num_waveforms: int = 4,
                                   debug: bool = False) -> List[float]:
    """
    Convert waveform regions to row boundaries
    
    Boundaries are placed between waveforms (in gaps)
    
    Args:
        waveform_regions: List of (start_y, end_y) tuples
        image_height: Total image height
        expected_num_waveforms: Expected number of waveforms
        debug: Print debug info
    
    Returns:
        List of boundary y-coordinates (including start and end)
    """
    header_start = image_height // 10
    
    if len(waveform_regions) == 0:
        # Fallback: even division
        rhythm_start = int(image_height * 0.90)
        return np.linspace(header_start, rhythm_start, expected_num_waveforms + 1).tolist()
    
    # Sort regions by start position
    waveform_regions = sorted(waveform_regions, key=lambda x: x[0])
    
    # Create boundaries:
    # - Start boundary: before first waveform
    # - Boundaries between waveforms: midpoint of gaps
    # - End boundary: after last waveform
    
    boundaries = [float(header_start)]
    
    # Add boundaries between waveforms
    for i in range(len(waveform_regions) - 1):
        current_end = waveform_regions[i][1]
        next_start = waveform_regions[i + 1][0]
        gap_midpoint = (current_end + next_start) / 2.0
        boundaries.append(float(gap_midpoint))
    
    # End boundary: after last waveform
    # Ensure we don't cut off the 4th waveform - use 95% of image or actual end, whichever is larger
    last_waveform_end = waveform_regions[-1][1]
    rhythm_start = max(int(image_height * 0.95), last_waveform_end)  # Use 95% or actual end, don't cut off
    rhythm_start = min(rhythm_start, image_height - 20)  # But don't exceed image bounds
    boundaries.append(float(rhythm_start))
    
    # Ensure we have the right number of boundaries
    if len(boundaries) < expected_num_waveforms + 1:
        # Not enough boundaries - use even division for missing ones
        if debug:
            print(f"  Warning: Only {len(boundaries)} boundaries, expected {expected_num_waveforms + 1}")
        # Fill in missing boundaries evenly
        while len(boundaries) < expected_num_waveforms + 1:
            # Add boundaries evenly spaced
            pass  # This case shouldn't happen if detection works
    
    if debug:
        print(f"  Boundaries from waveforms: {[f'{b:.1f}' for b in boundaries]}")
        if len(boundaries) > 1:
            spacings = np.diff(boundaries)
            print(f"  Spacings: {[f'{s:.1f}' for s in spacings]}")
    
    return boundaries


def detect_waveform_boundaries(image: np.ndarray,
                              expected_num_waveforms: int = 4,
                              grid_result: Optional[dict] = None,
                              debug: bool = False) -> List[float]:
    """
    Detect boundaries by finding actual waveform locations
    
    Args:
        image: ECG image
        expected_num_waveforms: Expected number of waveforms (default 4)
        grid_result: Grid detection result (for masking grid lines)
        debug: Print debug info
    
    Returns:
        List of boundary y-coordinates
    """
    # Detect waveform regions
    waveform_regions = detect_waveform_regions(
        image,
        expected_num_waveforms=expected_num_waveforms,
        grid_result=grid_result,
        debug=debug
    )
    
    # Convert to boundaries
    boundaries = waveform_regions_to_boundaries(
        waveform_regions,
        image.shape[0],
        expected_num_waveforms=expected_num_waveforms,
        debug=debug
    )
    
    return boundaries
