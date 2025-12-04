"""
Extract 4 full-width horizontal traces (rows) from ECG images
No vertical splitting - just detect row boundaries and extract full traces
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal
from lead_detection_layout import detect_signal_activity


def compute_horizontal_projection(image: np.ndarray, 
                                 threshold: int = 200) -> np.ndarray:
    """
    Compute horizontal projection (sum of dark pixels per row)
    ECG signals create peaks in the projection
    
    Args:
        image: ECG image (grayscale or color)
        threshold: Threshold for dark pixels (default 200)
    
    Returns:
        Horizontal projection array (sum of dark pixels per row)
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Create binary mask of dark pixels (ECG signal)
    dark_mask = gray < threshold
    
    # Sum across columns (horizontal projection)
    projection = np.sum(dark_mask, axis=1)
    
    return projection


def detect_four_rows_from_projection(image: np.ndarray,
                                    debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries using horizontal projection analysis
    
    Method: Find valleys (minima) in horizontal projection that separate rows
    ECG rows have high signal density, gaps between rows have low density
    
    Args:
        image: ECG image
        debug: Print debug info
    
    Returns:
        List of 5 row boundary y-coordinates (start, row1, row2, row3, row4, end)
    """
    height, width = image.shape[:2]
    
    # Compute horizontal projection
    projection = compute_horizontal_projection(image)
    
    # Smooth projection to reduce noise
    window_size = min(51, height // 20)
    if window_size % 2 == 0:
        window_size += 1
    if window_size >= 3:
        projection_smooth = signal.savgol_filter(projection, window_size, polyorder=2)
    else:
        projection_smooth = projection
    
    # Find header boundary (first significant signal)
    header_threshold = np.max(projection_smooth) * 0.1
    header_start = None
    for i in range(height // 10, height // 2):
        if projection_smooth[i] > header_threshold:
            header_start = i
            break
    
    if header_start is None:
        header_start = height // 10
    
    # Find rhythm strip boundary (last significant signal before bottom)
    # For clean images, we want to include the 4th row fully, not cut it off early
    # The rhythm strip is usually AFTER the 4 main rows, so we should look for where
    # the 4-row region ends, not where rhythm strip starts
    
    # Strategy: Find where signal density drops significantly after the main rows
    # Look for a large gap in signal density near the bottom
    rhythm_start = None
    
    # Check bottom portion of image for signal
    bottom_portion_start = int(height * 0.60)
    bottom_projection = projection_smooth[bottom_portion_start:]
    
    if len(bottom_projection) > 0:
        # Find where signal drops significantly (end of 4th row)
        max_signal = np.max(projection_smooth)
        threshold = max_signal * 0.15  # Lower threshold for rhythm strip detection
        
        # Look from 60% down to 90% of image height
        search_start = int(height * 0.90)
        search_end = int(height * 0.60)
        
        # Find last significant signal before a large drop
        last_signal_y = None
        for i in range(search_start, search_end, -1):
            if projection_smooth[i] > threshold:
                last_signal_y = i
                break
        
        if last_signal_y is not None:
            # For clean images, the 4th row should extend further down
            # Don't cut it off too early - use a larger buffer
            rhythm_start = min(height - 20, last_signal_y + 100)  # 100px buffer to include full 4th row
        else:
            # No clear signal found, use conservative default
            rhythm_start = int(height * 0.90)  # Include most of image
    else:
        rhythm_start = int(height * 0.90)
    
    # Ensure rhythm_start is reasonable
    # For clean images, rhythm strip is usually near the bottom
    rhythm_start = max(int(height * 0.75), min(rhythm_start, height - 20))
    
    # Focus on main region (between header and rhythm strip)
    main_region_start = header_start
    main_region_end = rhythm_start
    main_projection = projection_smooth[main_region_start:main_region_end]
    
    if len(main_projection) < 40:  # Need at least some data
        # Not enough data, use even division
        if debug:
            print("  Not enough data for projection analysis, using even division")
        return np.linspace(main_region_start, main_region_end, 5).tolist()
    
    # Find valleys (minima) in projection - these are row separators
    # Use peak finding in inverted projection (valleys become peaks)
    inverted = np.max(main_projection) - main_projection
    
    # For degraded images, use more lenient prominence to find valleys
    # Calculate prominence based on actual variation in the projection
    projection_std = np.std(main_projection)
    projection_range = np.max(main_projection) - np.min(main_projection)
    projection_mean = np.mean(main_projection)
    
    # Adaptive prominence: use smaller value for degraded images (less variation)
    if projection_range < projection_mean * 0.4:
        # Degraded image - less variation, use much smaller prominence
        prominence = projection_std * 0.2
        # Also try with very low prominence as backup
        min_prominence = np.max(inverted) * 0.02  # 2% of max
    else:
        # Clean image - more variation, use standard prominence
        prominence = projection_std * 0.5
    distance = len(main_projection) // 5  # Minimum distance between valleys (for 4 rows)
    
    # Try with adaptive prominence first
    peaks, properties = signal.find_peaks(inverted, 
                                         prominence=max(prominence, np.max(inverted) * 0.03),  # Minimum 3% of max
                                         distance=max(10, distance))
    
    # If we don't find enough valleys, try with even lower prominence
    if len(peaks) < 3:
        peaks_low, _ = signal.find_peaks(inverted,
                                        prominence=max(projection_std * 0.1, np.max(inverted) * 0.01),  # Very low: 1% of max
                                        distance=max(5, distance // 2))  # Smaller distance too
        if len(peaks_low) >= 3:
            peaks = peaks_low
            if debug:
                print(f"  Used lower prominence to find {len(peaks)} valleys")
    
    # Convert peak indices back to image coordinates
    valleys = peaks + main_region_start
    
    # Select 3 valleys (separators between 4 rows)
    # For degraded images, we need to be smarter about selecting valleys
    if len(valleys) >= 3:
        # Instead of just taking evenly spaced valleys, select based on depth
        # Calculate depth of each valley
        valley_depths = []
        for valley_idx in valleys:
            valley_pos = valley_idx - main_region_start
            if 0 <= valley_pos < len(main_projection):
                # Depth = difference between surrounding average and valley value
                window = 20
                left_start = max(0, valley_pos - window)
                right_end = min(len(main_projection), valley_pos + window)
                left_avg = np.mean(main_projection[left_start:valley_pos]) if valley_pos > left_start else main_projection[valley_pos]
                right_avg = np.mean(main_projection[valley_pos:right_end]) if right_end > valley_pos else main_projection[valley_pos]
                surrounding_avg = (left_avg + right_avg) / 2.0
                valley_value = main_projection[valley_pos]
                depth = surrounding_avg - valley_value
                valley_depths.append((valley_idx, depth))
        
        # Sort by depth (deepest valleys first)
        valley_depths.sort(key=lambda x: -x[1])
        
        # Take the 3 deepest valleys, but ensure they're reasonably spaced
        selected_valleys = []
        for valley_idx, depth in valley_depths:
            if len(selected_valleys) == 0:
                selected_valleys.append(valley_idx)
            else:
                # Check if this valley is far enough from already selected ones
                min_distance = len(main_projection) // 6  # At least 1/6 of region apart
                if all(abs(valley_idx - v) >= min_distance for v in selected_valleys):
                    selected_valleys.append(valley_idx)
                if len(selected_valleys) >= 3:
                    break
        
        # If we don't have 3 good valleys, fill with evenly spaced from remaining
        if len(selected_valleys) < 3:
            remaining = [v for v in valleys if v not in selected_valleys]
            if len(remaining) > 0:
                needed = 3 - len(selected_valleys)
                if len(remaining) >= needed:
                    # Take evenly spaced from remaining
                    indices = np.linspace(0, len(remaining) - 1, needed, dtype=int)
                    selected_valleys.extend([remaining[i] for i in indices])
                else:
                    selected_valleys.extend(remaining)
        
        # Ensure we have exactly 3 valleys
        if len(selected_valleys) > 3:
            # Keep the 3 deepest, but ensure they're reasonably spaced
            selected_valleys = []
            for valley_idx, depth in valley_depths:
                if len(selected_valleys) == 0:
                    selected_valleys.append(valley_idx)
                else:
                    min_distance = len(main_projection) // 6
                    if all(abs(valley_idx - v) >= min_distance for v in selected_valleys):
                        selected_valleys.append(valley_idx)
                    if len(selected_valleys) >= 3:
                        break
            # If still don't have 3, just take top 3 by depth
            if len(selected_valleys) < 3:
                selected_valleys = [v for v, _ in valley_depths[:3]]
        elif len(selected_valleys) < 3:
            # Fill with evenly spaced from all valleys
            indices = np.linspace(0, len(valleys) - 1, 3, dtype=int)
            selected_valleys = [valleys[i] for i in indices]
        
        # Sort and create boundaries
        selected_valleys = np.sort(selected_valleys)
        
        # For clean images, ensure boundaries create roughly uniform rows
        # Check if spacing is very uneven - if so, prefer evenly spaced valleys
        if len(selected_valleys) == 3:
            spacings = [
                selected_valleys[0] - main_region_start,
                selected_valleys[1] - selected_valleys[0],
                selected_valleys[2] - selected_valleys[1],
                main_region_end - selected_valleys[2]
            ]
            spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else 1.0
            
            # If spacing is very uneven (CV > 0.2), prefer evenly spaced selection
            # For clean images, we want CV < 0.15 ideally
            if spacing_cv > 0.2 and len(valleys) >= 3:
                if debug:
                    print(f"  Spacing uneven (CV={spacing_cv:.3f}), trying evenly spaced selection")
                
                # For clean images, prioritize uniform spacing
                # Calculate what uniform spacing should be
                total_height = main_region_end - main_region_start
                uniform_spacing = total_height / 4.0  # 4 rows = 3 gaps + start/end
                
                # Calculate ideal positions for uniform spacing
                ideal_positions = [
                    main_region_start + uniform_spacing,
                    main_region_start + uniform_spacing * 2,
                    main_region_start + uniform_spacing * 3
                ]
                
                # Find valleys closest to ideal positions, but ensure they're distinct
                selected_valleys_uniform = []
                used_indices = set()
                for ideal_pos in ideal_positions:
                    # Find closest unused valley
                    best_idx = None
                    best_dist = float('inf')
                    for idx, valley in enumerate(valleys):
                        if idx not in used_indices:
                            dist = abs(valley - ideal_pos)
                            if dist < best_dist:
                                best_dist = dist
                                best_idx = idx
                    
                    if best_idx is not None:
                        selected_valleys_uniform.append(valleys[best_idx])
                        used_indices.add(best_idx)
                
                # If we got 3 distinct valleys, use them
                if len(selected_valleys_uniform) == 3:
                    selected_valleys = sorted(selected_valleys_uniform)
                    if debug:
                        print(f"  Selected valleys for uniform spacing: {[f'{v:.1f}' for v in selected_valleys]}")
                else:
                    # If we couldn't get 3 distinct valleys, use ideal positions directly
                    # This ensures uniform spacing even if valleys aren't perfectly positioned
                    if debug:
                        print(f"  Couldn't find 3 distinct valleys, using ideal positions: {[f'{p:.1f}' for p in ideal_positions]}")
                    selected_valleys = ideal_positions
                
                # Recalculate spacing after selection
                spacings = [
                    selected_valleys[0] - main_region_start,
                    selected_valleys[1] - selected_valleys[0],
                    selected_valleys[2] - selected_valleys[1],
                    main_region_end - selected_valleys[2]
                ]
                spacing_cv_new = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else 1.0
                
                # If spacing is still not uniform enough (CV > 0.15), use ideal positions directly
                # This ensures perfect uniformity for clean images
                if spacing_cv_new > 0.15:
                    if debug:
                        print(f"  Spacing still uneven (CV={spacing_cv_new:.3f}), using ideal positions for perfect uniformity")
                    selected_valleys = ideal_positions
                    # Recalculate with ideal positions
                    spacings = [
                        ideal_positions[0] - main_region_start,
                        ideal_positions[1] - ideal_positions[0],
                        ideal_positions[2] - ideal_positions[1],
                        main_region_end - ideal_positions[2]
                    ]
                    spacing_cv_new = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else 0.0
                    if debug:
                        print(f"  After using ideal positions, CV={spacing_cv_new:.3f}, spacings={[f'{s:.1f}' for s in spacings]}")
                else:
                    if debug:
                        print(f"  After uniform selection, CV={spacing_cv_new:.3f}, spacings={[f'{s:.1f}' for s in spacings]}")
        
        # Ensure selected_valleys is a list
        if isinstance(selected_valleys, np.ndarray):
            selected_valleys = selected_valleys.tolist()
        elif not isinstance(selected_valleys, list):
            selected_valleys = list(selected_valleys)
        
        boundaries = [float(main_region_start)] + [float(v) for v in selected_valleys] + [float(main_region_end)]
    else:
        # Not enough valleys found, use even division
        if debug:
            print(f"  Only found {len(valleys)} valleys, using even division")
        boundaries = np.linspace(main_region_start, main_region_end, 5).tolist()
    
    if debug:
        print(f"  Detected 4 rows using projection analysis")
        print(f"  Header start: {header_start:.1f}, Rhythm start: {rhythm_start:.1f}")
        print(f"  Main region: [{main_region_start:.1f}, {main_region_end:.1f}], height={main_region_end-main_region_start:.1f}")
        print(f"  Found {len(valleys)} valleys: {[f'{v:.1f}' for v in valleys]}")
        print(f"  Selected valleys: {[f'{v:.1f}' for v in selected_valleys]}")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        spacings = np.diff(boundaries)
        print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
        if len(spacings) > 0:
            spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else 0
            print(f"  Spacing CV: {spacing_cv:.3f}")
    
    return boundaries


def detect_four_rows_from_grid(h_lines: np.ndarray,
                               image_height: int,
                               debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries by clustering grid lines
    
    Method: Cluster horizontal grid lines into groups, use cluster boundaries
    
    Args:
        h_lines: Horizontal grid lines (sorted)
        image_height: Image height
        debug: Print debug info
    
    Returns:
        List of 5 row boundary y-coordinates
    """
    num_rows = 4
    
    if len(h_lines) < num_rows:
        # Not enough lines, use even division
        header_start = image_height // 10
        rhythm_start = int(image_height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()
    
    # Filter out header region
    header_threshold = image_height * 0.10
    main_lines = h_lines[h_lines > header_threshold]
    
    if len(main_lines) < num_rows:
        header_start = float(header_threshold)
        rhythm_start = float(image_height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()
    
    # Find rhythm strip boundary (large gap)
    rhythm_start = None
    spacings = np.diff(main_lines)
    median_spacing = np.median(spacings)
    
    # Look for large gap indicating rhythm strip
    for i in range(len(main_lines) - 1):
        if spacings[i] > median_spacing * 2.5:
            rhythm_start = main_lines[i]
            break
    
    if rhythm_start is None:
        rhythm_start = float(image_height * 0.65)
    
    # Filter main region lines
    main_region_lines = main_lines[main_lines < rhythm_start]
    
    if len(main_region_lines) < num_rows:
        header_start = float(main_lines[0])
        return np.linspace(header_start, rhythm_start, 5).tolist()
    
    # Cluster lines into 4 groups using k-means-like approach
    # Divide lines into 4 equal-sized groups
    num_lines_per_row = len(main_region_lines) // num_rows
    
    boundaries = [float(main_region_lines[0])]
    
    for i in range(1, num_rows):
        idx = i * num_lines_per_row
        if idx < len(main_region_lines):
            boundaries.append(float(main_region_lines[idx]))
    
    boundaries.append(float(rhythm_start))
    
    if debug:
        print(f"  Detected 4 rows using grid clustering")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        spacings = np.diff(boundaries)
        print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
    
    return boundaries


def detect_four_rows_from_signal_density(image: np.ndarray,
                                        debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries using signal density analysis
    
    Method: Divide image into strips, find strips with high signal density,
            identify gaps between dense regions
    
    Args:
        image: ECG image
        debug: Print debug info
    
    Returns:
        List of 5 row boundary y-coordinates
    """
    height, width = image.shape[:2]
    
    # Divide into vertical strips and compute signal density
    strip_height = height // 50  # Analyze in small strips
    densities = []
    strip_centers = []
    
    for y in range(height // 10, int(height * 0.65), strip_height):
        strip = image[y:y+strip_height, :]
        # Check if strip has signal activity
        has_signal = detect_signal_activity(strip, threshold=0.02) if strip.size > 0 else False
        density = 1.0 if has_signal else 0.0
        densities.append(density)
        strip_centers.append(y + strip_height // 2)
    
    if len(densities) < 8:  # Need at least some strips
        # Not enough data
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()
    
    densities = np.array(densities)
    strip_centers = np.array(strip_centers)
    
    # Smooth densities
    if len(densities) > 5:
        densities_smooth = signal.savgol_filter(densities, min(5, len(densities)//2*2+1), 2)
    else:
        densities_smooth = densities
    
    # Find valleys (low density = gaps between rows)
    inverted = np.max(densities_smooth) - densities_smooth
    prominence = np.std(densities_smooth) * 0.3
    distance = len(densities_smooth) // 5  # For 4 rows
    
    peaks, _ = signal.find_peaks(inverted, prominence=prominence, distance=max(3, distance))
    
    # Convert to y-coordinates
    valleys = strip_centers[peaks] if len(peaks) > 0 else []
    
    # Select boundaries
    header_start = height // 10
    rhythm_start = int(height * 0.65)
    
    if len(valleys) >= 3:
        # Select evenly spaced valleys
        if len(valleys) > 3:
            indices = np.linspace(0, len(valleys) - 1, 3, dtype=int)
            selected_valleys = valleys[indices]
        else:
            selected_valleys = valleys
        
        selected_valleys = np.sort(selected_valleys)
        boundaries = [float(header_start)] + selected_valleys.tolist() + [float(rhythm_start)]
    else:
        # Even division fallback
        boundaries = np.linspace(header_start, rhythm_start, 5).tolist()
    
    if debug:
        print(f"  Detected 4 rows using signal density")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        spacings = np.diff(boundaries)
        print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
    
    return boundaries


def detect_four_rows_dynamic(image: np.ndarray,
                            grid_result: Optional[dict] = None,
                            method: str = 'auto',
                            debug: bool = False) -> List[float]:
    """
    Dynamically detect 4 row boundaries using multiple methods
    
    Args:
        image: ECG image
        grid_result: Optional grid detection results (for grid-based methods)
        method: Detection method ('auto', 'projection', 'grid', 'density')
        debug: Print debug info
    
    Returns:
        List of 5 boundary y-coordinates (start, row1, row2, row3, row4, end)
    """
    if method == 'auto':
        # Try multiple methods and choose best
        methods = ['projection', 'grid', 'density']
        best_boundaries = None
        best_score = -1
        
        for m in methods:
            try:
                if m == 'projection':
                    boundaries = detect_four_rows_from_projection(image, debug=False)
                elif m == 'grid' and grid_result is not None:
                    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
                    boundaries = detect_four_rows_from_grid(h_lines, image.shape[0], debug=False)
                elif m == 'density':
                    boundaries = detect_four_rows_from_signal_density(image, debug=False)
                else:
                    continue
                
                # Score: prefer boundaries that are evenly spaced
                if len(boundaries) == 5:  # 4 rows = 5 boundaries
                    spacings = np.diff(boundaries)
                    spacing_std = np.std(spacings)
                    spacing_mean = np.mean(spacings)
                    score = spacing_mean / (spacing_std + 1)  # Higher is better (more uniform)
                    
                    if score > best_score:
                        best_score = score
                        best_boundaries = boundaries
                        if debug:
                            print(f"  Method '{m}' score: {score:.2f}")
            except Exception as e:
                if debug:
                    print(f"  Method '{m}' failed: {e}")
                continue
        
        if best_boundaries is not None:
            if debug:
                print(f"  Selected best method with score: {best_score:.2f}")
            return best_boundaries
    
    # Use specified method
    if method == 'projection':
        return detect_four_rows_from_projection(image, debug=debug)
    elif method == 'grid' and grid_result is not None:
        h_lines = np.array(sorted(grid_result.get('h_lines', [])))
        return detect_four_rows_from_grid(h_lines, image.shape[0], debug=debug)
    elif method == 'density':
        return detect_four_rows_from_signal_density(image, debug=debug)
    else:
        # Fallback: even division
        height = image.shape[0]
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()


def extract_four_rows_after_preprocessing(preprocessed_image: np.ndarray,
                                          original_image: np.ndarray,
                                          grid_result: Optional[dict] = None,
                                          row_method: str = 'auto',
                                          debug: bool = False) -> List[Dict]:
    """
    Extract 4 full-width horizontal traces (rows) using preprocessed image for detection,
    but extract from original image to preserve original colors.
    
    This should be called AFTER preprocessing (document extraction + resizing).
    Uses preprocessed image for boundary detection (clean, standardized), but extracts
    rows from original image (preserves original colors).
    
    Args:
        preprocessed_image: Preprocessed image (for detecting boundaries - already cleaned and resized)
        original_image: Original image (for extracting rows - preserves original colors)
        grid_result: Optional grid detection results
        row_method: Method for row detection ('auto', 'projection', 'grid', 'density')
        debug: Print debug info
    
    Returns:
        List of 4 row dictionaries:
        [
            {
                'row': 0,
                'y_start': int,
                'y_end': int,
                'x_start': 0,  # Full width
                'x_end': width,  # Full width
                'image': np.ndarray  # Extracted row image from ORIGINAL image (original colors)
            },
            ...
        ]
    """
    prep_height, prep_width = preprocessed_image.shape[:2]
    orig_height, orig_width = original_image.shape[:2]
    
    # Calculate scaling factors from preprocessed to original
    scale_y = orig_height / prep_height
    scale_x = orig_width / prep_width
    
    if debug:
        print("="*60)
        print("EXTRACTING 4 ROWS: Detect on Preprocessed, Extract from Original")
        print("="*60)
        print(f"  Preprocessed image: {prep_width}×{prep_height} (for detection)")
        print(f"  Original image: {orig_width}×{orig_height} (for extraction)")
        print(f"  Scale factors: x={scale_x:.3f}, y={scale_y:.3f}")
    
    # Detect row boundaries dynamically on PREPROCESSED image (clean, standardized)
    # But validate on ORIGINAL image (where gaps are actually visible)
    from row_detector_robust import detect_rows_robust_with_validation
    row_boundaries_prep = detect_rows_robust_with_validation(
        preprocessed_image,  # For detection
        original_image,      # For validation
        grid_result, 
        debug=debug
    )
    
    # Ensure we have at least 2 boundaries (for at least 1 row)
    if len(row_boundaries_prep) < 2:
        if debug:
            print(f"  Warning: Not enough boundaries ({len(row_boundaries_prep)}), using fallback")
        header_start = prep_height // 10
        rhythm_start = int(prep_height * 0.65)
        # Default to 4 rows if detection fails
        row_boundaries_prep = np.linspace(header_start, rhythm_start, 5).tolist()
    
    # Scale boundaries from preprocessed coordinates to original coordinates
    row_boundaries_orig = [boundary * scale_y for boundary in row_boundaries_prep]
    
    if debug:
        print(f"\n  Boundaries (preprocessed): {[f'{b:.1f}' for b in row_boundaries_prep]}")
        print(f"  Boundaries (original, scaled): {[f'{b:.1f}' for b in row_boundaries_orig]}")
        spacings_prep = np.diff(row_boundaries_prep)
        spacings_orig = np.diff(row_boundaries_orig)
        print(f"  Row spacings (preprocessed): {[f'{s:.1f}' for s in spacings_prep]}")
        print(f"  Row spacings (original): {[f'{s:.1f}' for s in spacings_orig]}")
    
    # Extract each row from ORIGINAL image using scaled boundaries
    rows = []
    num_rows = len(row_boundaries_orig) - 1  # Dynamic number of rows
    
    for row_idx in range(num_rows):
        y_start = int(row_boundaries_orig[row_idx])
        y_end = int(row_boundaries_orig[row_idx + 1])
        
        # Ensure boundaries are within original image bounds
        y_start = max(0, min(y_start, orig_height - 1))
        y_end = max(y_start + 1, min(y_end, orig_height))
        
        # Extract full-width row image from ORIGINAL image (preserves original colors)
        row_image = original_image[y_start:y_end, :]
        
        if row_image.size == 0:
            if debug:
                print(f"  Warning: Row {row_idx} is empty")
            continue
        
        row_data = {
            'row': row_idx,
            'y_start': y_start,
            'y_end': y_end,
            'x_start': 0,
            'x_end': orig_width,
            'image': row_image.copy(),  # Full-width row image from ORIGINAL (original colors)
            'height': y_end - y_start,
            'width': orig_width
        }
        
        rows.append(row_data)
        
        if debug:
            print(f"  Row {row_idx}: y=[{y_start}, {y_end}], height={y_end-y_start:.1f}px, width={orig_width}px")
    
    if debug:
        print(f"\nExtracted {len(rows)} full-width rows from ORIGINAL image (original colors)")
        if len(rows) == 4:
            avg_height = np.mean([r['height'] for r in rows])
            print(f"  Average row height: {avg_height:.1f}px")
    
    return rows


def split_row_into_three_columns(row_image: np.ndarray,
                                 x_start: int = 0,
                                 debug: bool = False) -> List[Tuple[int, int]]:
    """
    Split a single row into 3 equal horizontal parts
    
    Args:
        row_image: Image of a single row
        x_start: Starting x-coordinate (for absolute coordinates)
        debug: Print debug info
    
    Returns:
        List of (x_start, x_end) tuples for each column
    """
    width = row_image.shape[1]
    
    # Simple: divide into 3 equal parts
    col_width = width / 3.0
    
    columns = [
        (x_start + int(0 * col_width), x_start + int(1 * col_width)),
        (x_start + int(1 * col_width), x_start + int(2 * col_width)),
        (x_start + int(2 * col_width), x_start + width)
    ]
    
    if debug:
        print(f"    Split row into 3 columns: {columns}")
    
    return columns


def visualize_four_rows_with_columns(original_image: np.ndarray,
                                     rows: List[Dict],
                                     save_path: str,
                                     max_size_mb: float = 4.0):
    """
    Visualize the 4 extracted rows with 3 columns each on the original image
    
    Args:
        original_image: Original ECG image (with original colors)
        rows: List of row dictionaries from extract_four_rows
        save_path: Path to save visualization
        max_size_mb: Maximum file size in MB
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    
    # Show ORIGINAL image (so you can see actual traces)
    if len(original_image.shape) == 3:
        ax.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(original_image, cmap='gray')
    
    # Draw row boundaries and columns
    row_colors = ['red', 'blue', 'green', 'orange']
    col_colors = ['cyan', 'yellow', 'magenta']
    
    for i, row in enumerate(rows):
        row_color = row_colors[i] if i < len(row_colors) else 'yellow'
        
        y_start = row['y_start']
        y_end = row['y_end']
        x_start = row['x_start']
        x_end = row['x_end']
        
        # Draw row boundary
        rect_row = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                            fill=False, edgecolor=row_color, linewidth=3, alpha=0.8)
        ax.add_patch(rect_row)
        
        # Draw horizontal line at boundaries
        ax.axhline(y=y_start, color=row_color, linewidth=2, linestyle='--', alpha=0.6)
        if i == len(rows) - 1:  # Last row, also draw bottom boundary
            ax.axhline(y=y_end, color=row_color, linewidth=2, linestyle='--', alpha=0.6)
        
        # Split row into 3 columns and draw column boundaries
        row_image = row['image']
        columns = split_row_into_three_columns(row_image, x_start=0, debug=False)
        
        for col_idx, (col_x_start, col_x_end) in enumerate(columns):
            col_color = col_colors[col_idx] if col_idx < len(col_colors) else 'white'
            
            # Draw column boundary (vertical line)
            ax.axvline(x=col_x_start, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
            if col_idx == 2:  # Last column, also draw right boundary
                ax.axvline(x=col_x_end, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
            
            # Draw column rectangle
            rect_col = Rectangle((col_x_start, y_start), col_x_end - col_x_start, y_end - y_start,
                               fill=False, edgecolor=col_color, linewidth=1.5, linestyle=':', alpha=0.5)
            ax.add_patch(rect_col)
        
        # Label row
        ax.text(x_start + 20, y_start + 30, f"Row {row['row']}",
               color=row_color, fontsize=14, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_title(f"Extracted 4 Rows × 3 Columns (on Original Image)", fontsize=16)
    ax.axis('off')
    
    plt.tight_layout()
    
    # Save with appropriate DPI
    dpi = 100
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    # Check file size
    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    if file_size_mb > max_size_mb:
        dpi = int(dpi * (max_size_mb / file_size_mb) * 0.9)
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        
        if len(original_image.shape) == 3:
            ax.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(original_image, cmap='gray')
        
        for i, row in enumerate(rows):
            row_color = row_colors[i] if i < len(row_colors) else 'yellow'
            y_start = row['y_start']
            y_end = row['y_end']
            x_start = row['x_start']
            x_end = row['x_end']
            
            rect_row = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                                fill=False, edgecolor=row_color, linewidth=3, alpha=0.8)
            ax.add_patch(rect_row)
            
            row_image = row['image']
            columns = split_row_into_three_columns(row_image, x_start=0, debug=False)
            
            for col_idx, (col_x_start, col_x_end) in enumerate(columns):
                col_color = col_colors[col_idx] if col_idx < len(col_colors) else 'white'
                ax.axvline(x=col_x_start, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
                if col_idx == 2:
                    ax.axvline(x=col_x_end, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
        
        ax.set_title(f"Extracted 4 Rows × 3 Columns", fontsize=16)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    return file_size_mb


def visualize_four_rows(image: np.ndarray,
                       rows: List[Dict],
                       save_path: str,
                       max_size_mb: float = 4.0):
    """
    Visualize the 4 extracted rows on the original image
    
    Args:
        image: Original ECG image
        rows: List of row dictionaries from extract_four_rows
        save_path: Path to save visualization
        max_size_mb: Maximum file size in MB
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    
    # Show image
    if len(image.shape) == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap='gray')
    
    # Draw row boundaries
    colors = ['red', 'blue', 'green', 'orange']
    
    for i, row in enumerate(rows):
        if i < len(colors):
            color = colors[i]
        else:
            color = 'yellow'
        
        y_start = row['y_start']
        y_end = row['y_end']
        x_start = row['x_start']
        x_end = row['x_end']
        
        # Draw rectangle around row
        rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                        fill=False, edgecolor=color, linewidth=3, alpha=0.8)
        ax.add_patch(rect)
        
        # Draw horizontal line at boundaries
        ax.axhline(y=y_start, color=color, linewidth=2, linestyle='--', alpha=0.6)
        if i == len(rows) - 1:  # Last row, also draw bottom boundary
            ax.axhline(y=y_end, color=color, linewidth=2, linestyle='--', alpha=0.6)
        
        # Label
        ax.text(x_start + 20, y_start + 30, f"Row {row['row']}",
               color=color, fontsize=14, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_title(f"Extracted 4 Full-Width Rows", fontsize=16)
    ax.axis('off')
    
    plt.tight_layout()
    
    # Save with appropriate DPI
    dpi = 100
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    # Check file size
    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    if file_size_mb > max_size_mb:
        dpi = int(dpi * (max_size_mb / file_size_mb) * 0.9)
        fig, ax = plt.subplots(1, 1, figsize=(20, 12))
        
        if len(image.shape) == 3:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(image, cmap='gray')
        
        for i, row in enumerate(rows):
            if i < len(colors):
                color = colors[i]
            else:
                color = 'yellow'
            
            y_start = row['y_start']
            y_end = row['y_end']
            x_start = row['x_start']
            x_end = row['x_end']
            
            rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                            fill=False, edgecolor=color, linewidth=3, alpha=0.8)
            ax.add_patch(rect)
        
        ax.set_title(f"Extracted 4 Full-Width Rows", fontsize=16)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    return file_size_mb
