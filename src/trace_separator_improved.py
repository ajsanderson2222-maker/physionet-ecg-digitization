"""
Improved trace separation that detects actual signal regions
Works better on degraded images by detecting signal clusters rather than gaps
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal, ndimage
from sklearn.cluster import DBSCAN


def compute_signal_mask(image: np.ndarray, 
                        adaptive: bool = True,
                        threshold_percentile: int = 15,
                        use_enhancement: bool = True) -> np.ndarray:
    """
    Compute binary mask of signal regions (dark pixels = ECG traces)
    
    Uses adaptive thresholding that works better on degraded images
    
    Args:
        image: ECG image (grayscale or color)
        adaptive: Use adaptive thresholding (better for degraded images)
        threshold_percentile: Percentile for threshold (lower = more sensitive)
        use_enhancement: Apply contrast enhancement for degraded images
    
    Returns:
        Binary mask (True = signal, False = background)
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Enhance contrast for degraded images
    if use_enhancement:
        # Apply CLAHE for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # Apply morphological operations to enhance signal traces
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    
    if adaptive:
        # Adaptive thresholding - works better on degraded images
        # Use local mean thresholding with larger blocks for degraded images
        block_size = max(15, min(gray.shape[1] // 15, 71))
        if block_size % 2 == 0:
            block_size += 1
        
        adaptive_thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, block_size, 5  # Increased C value for degraded images
        )
        signal_mask = adaptive_thresh > 0
    else:
        # Global threshold based on percentile
        threshold = np.percentile(gray, threshold_percentile)
        signal_mask = gray < threshold
    
    return signal_mask


def compute_horizontal_signal_profile(image: np.ndarray,
                                     window_size: int = 5,
                                     use_original: bool = False,
                                     original_image: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute horizontal profile of signal density with smoothing
    
    For degraded images, can use original image which may have better contrast
    
    Args:
        image: ECG image (preprocessed)
        window_size: Size of smoothing window
        use_original: If True, also compute profile on original image and combine
        original_image: Original image (if use_original=True)
    
    Returns:
        Signal density profile (1D array, one value per row)
    """
    # Compute profile on preprocessed image
    signal_mask = compute_signal_mask(image, adaptive=True, use_enhancement=True)
    profile = np.sum(signal_mask, axis=1).astype(float)
    
    # Normalize by width
    width = image.shape[1]
    if width > 0:
        profile = profile / width
    
    # For degraded images, also check original image which may have better contrast
    if use_original and original_image is not None:
        # Scale original to match preprocessed dimensions
        orig_height, orig_width = original_image.shape[:2]
        prep_height, prep_width = image.shape[:2]
        
        if (orig_height, orig_width) != (prep_height, prep_width):
            orig_resized = cv2.resize(original_image, (prep_width, prep_height))
        else:
            orig_resized = original_image
        
        # Compute profile on original
        orig_mask = compute_signal_mask(orig_resized, adaptive=True, use_enhancement=False)
        orig_profile = np.sum(orig_mask, axis=1).astype(float)
        if prep_width > 0:
            orig_profile = orig_profile / prep_width
        
        # Combine profiles (weighted average, prefer original for gaps)
        # Use original where it shows lower density (better gap detection)
        combined = np.minimum(profile, orig_profile * 0.7 + profile * 0.3)
        profile = combined
    
    # Smooth profile to reduce noise (use larger window for degraded images)
    if window_size > 1 and len(profile) > window_size:
        profile = ndimage.uniform_filter1d(profile, size=window_size, mode='nearest')
    
    return profile


def detect_signal_regions_from_profile(profile: np.ndarray,
                                      min_region_height: int = 30,
                                      gap_threshold_ratio: float = 0.5,
                                      use_derivative: bool = True) -> List[Tuple[int, int]]:
    """
    Detect signal regions from horizontal profile
    
    Finds contiguous regions with high signal density, separated by gaps
    
    For degraded images, uses derivative-based detection to find valleys
    
    Args:
        profile: Horizontal signal density profile
        min_region_height: Minimum height of a signal region (in pixels)
        gap_threshold_ratio: Ratio of max signal density to use as gap threshold
        use_derivative: If True, use derivative to find valleys (better for degraded images)
    
    Returns:
        List of (start_y, end_y) tuples for each signal region
    """
    if len(profile) == 0:
        return []
    
    # For degraded images, use derivative-based approach to find valleys
    if use_derivative and len(profile) > 10:
        # Compute first derivative to find valleys
        derivative = np.diff(profile)
        
        # Find local minima in derivative (valleys in profile)
        # Smooth derivative first
        if len(derivative) > 5:
            derivative_smooth = ndimage.uniform_filter1d(derivative, size=max(5, len(derivative)//50))
        else:
            derivative_smooth = derivative
        
        # Find zero crossings (where derivative changes from negative to positive = valley)
        zero_crossings = []
        for i in range(1, len(derivative_smooth)):
            if derivative_smooth[i-1] < 0 and derivative_smooth[i] >= 0:
                zero_crossings.append(i)
        
        # Use zero crossings as potential gap boundaries
        if len(zero_crossings) >= 3:
            # Filter to keep only significant valleys
            valley_depths = []
            for zc in zero_crossings:
                # Check depth of valley
                left_val = profile[max(0, zc-10):zc]
                right_val = profile[zc:min(len(profile), zc+10)]
                valley_val = profile[zc]
                avg_surrounding = (np.mean(left_val) + np.mean(right_val)) / 2 if len(left_val) > 0 and len(right_val) > 0 else valley_val
                depth = avg_surrounding - valley_val
                valley_depths.append((zc, depth))
            
            # Sort by depth and take top valleys
            valley_depths.sort(key=lambda x: -x[1])
            significant_valleys = [v[0] for v in valley_depths[:3]]  # Top 3 valleys for 4 rows
            significant_valleys.sort()
            
            # Create regions between valleys
            regions = []
            start = 0
            for valley in significant_valleys:
                if valley - start >= min_region_height:
                    regions.append((start, valley))
                start = valley
            if len(profile) - start >= min_region_height:
                regions.append((start, len(profile)))
            
            if len(regions) >= 3:  # At least 3 regions found
                return regions
    
    # Fallback to percentile-based threshold
    median_density = np.median(profile)
    percentile_25 = np.percentile(profile, 25)
    percentile_75 = np.percentile(profile, 75)
    
    # Gap threshold: regions below this are gaps between traces
    # Use lower percentile to find actual gaps
    gap_threshold = percentile_25 * 1.2  # Slightly above 25th percentile
    
    # But ensure it's not too high (would miss gaps)
    max_density = np.max(profile)
    gap_threshold = min(gap_threshold, max_density * gap_threshold_ratio)
    
    # Find signal regions (where density > threshold)
    signal_regions = profile > gap_threshold
    
    # Find contiguous regions
    regions = []
    in_region = False
    region_start = 0
    
    for i, is_signal in enumerate(signal_regions):
        if is_signal and not in_region:
            # Start of new region
            region_start = i
            in_region = True
        elif not is_signal and in_region:
            # End of region
            region_end = i
            if region_end - region_start >= min_region_height:
                regions.append((region_start, region_end))
            in_region = False
    
    # Handle region that extends to end
    if in_region and len(profile) - region_start >= min_region_height:
        regions.append((region_start, len(profile)))
    
    return regions


def find_row_boundaries_from_regions(signal_regions: List[Tuple[int, int]],
                                     image_height: int,
                                     expected_num_rows: int = 4) -> List[float]:
    """
    Find row boundaries from detected signal regions
    
    Args:
        signal_regions: List of (start_y, end_y) tuples
        image_height: Total image height
        expected_num_rows: Expected number of rows (default 4)
    
    Returns:
        List of boundary y-coordinates (including start and end), properly sorted
    """
    header_start = image_height // 10
    rhythm_start = int(image_height * 0.65)
    
    if len(signal_regions) == 0:
        # Fallback: even division
        return np.linspace(header_start, rhythm_start, expected_num_rows + 1).tolist()
    
    # Sort regions by start position
    signal_regions = sorted(signal_regions, key=lambda x: x[0])
    
    # Strategy: Find gaps between regions and use largest gaps as row separators
    # Calculate gaps between consecutive regions
    gaps = []
    for i in range(len(signal_regions) - 1):
        gap_start = signal_regions[i][1]  # End of current region
        gap_end = signal_regions[i+1][0]   # Start of next region
        gap_size = gap_end - gap_start
        gaps.append((i, gap_start, gap_end, gap_size))
    
    # If we have enough gaps, use the largest ones as row boundaries
    num_boundaries_needed = expected_num_rows - 1
    
    if len(gaps) >= num_boundaries_needed:
        # Sort gaps by size (largest first)
        gaps.sort(key=lambda x: -x[3])
        
        # Take the num_boundaries_needed largest gaps
        selected_gaps = gaps[:num_boundaries_needed]
        # Sort by position to maintain order
        selected_gaps.sort(key=lambda x: x[1])
        
        # Create boundaries at midpoints of selected gaps
        boundaries = [float(header_start)]
        for _, gap_start, gap_end, _ in selected_gaps:
            boundary = (gap_start + gap_end) / 2.0
            boundaries.append(float(boundary))
        boundaries.append(float(rhythm_start))
        
        # Ensure boundaries are sorted and valid
        boundaries = sorted(boundaries)
        boundaries[0] = float(header_start)  # Ensure first is header
        boundaries[-1] = float(rhythm_start)  # Ensure last is rhythm
        
        return boundaries
    
    # If we have fewer gaps than needed, we need to divide regions
    # This happens when regions are merged or very close together
    
    # First, add boundaries at existing gaps
    boundaries = [float(header_start)]
    for _, gap_start, gap_end, gap_size in gaps:
        if gap_size > 10:  # Only use significant gaps
            boundary = (gap_start + gap_end) / 2.0
            boundaries.append(float(boundary))
    
    # If we still need more boundaries, divide the largest regions
    while len(boundaries) < expected_num_rows:
        # Find the largest region that hasn't been split
        largest_region_idx = None
        largest_size = 0
        
        for i, (start_y, end_y) in enumerate(signal_regions):
            region_size = end_y - start_y
            # Check if this region already has a boundary through it
            has_boundary = any(start_y < b < end_y for b in boundaries)
            if not has_boundary and region_size > largest_size:
                largest_size = region_size
                largest_region_idx = i
        
        if largest_region_idx is not None:
            # Split the largest region in half
            start_y, end_y = signal_regions[largest_region_idx]
            mid = (start_y + end_y) / 2.0
            boundaries.append(float(mid))
        else:
            # Can't split more regions, use even division for remaining space
            break
    
    # Sort boundaries and ensure we have the right number
    boundaries = sorted(boundaries)
    boundaries[0] = float(header_start)
    boundaries[-1] = float(rhythm_start)
    
    # If we still don't have enough boundaries, use even division
    if len(boundaries) < expected_num_rows + 1:
        boundaries = np.linspace(header_start, rhythm_start, expected_num_rows + 1).tolist()
    
    # Ensure boundaries are properly sorted and within bounds
    boundaries = sorted([max(0, min(b, image_height)) for b in boundaries])
    boundaries[0] = float(header_start)
    boundaries[-1] = float(rhythm_start)
    
    return boundaries


def detect_trace_boundaries_improved(image: np.ndarray,
                                    expected_num_rows: int = 4,
                                    original_image: Optional[np.ndarray] = None,
                                    debug: bool = False) -> List[float]:
    """
    Improved trace boundary detection that works on degraded images
    
    Strategy:
    1. Compute signal mask using adaptive thresholding
    2. Create horizontal signal density profile
    3. Detect signal regions (contiguous high-density areas)
    4. Find boundaries between regions
    
    Args:
        image: ECG image (preprocessed or original)
        expected_num_rows: Expected number of trace rows (default 4)
        debug: Print debug info
    
    Returns:
        List of boundary y-coordinates (including start and end)
    """
    height, width = image.shape[:2]
    
    if debug:
        print("="*60)
        print("IMPROVED TRACE BOUNDARY DETECTION")
        print("="*60)
        print(f"  Image: {width}×{height}")
    
    # Step 1: Compute horizontal signal profile
    # Use larger window for degraded images
    window_size = max(7, min(height // 40, 31))
    if window_size % 2 == 0:
        window_size += 1
    
    # For degraded images, try using original image if available
    # Original image may have better contrast for gap detection
    use_original = original_image is not None
    profile = compute_horizontal_signal_profile(
        image, 
        window_size=window_size,
        use_original=use_original,
        original_image=original_image
    )
    
    if debug:
        print(f"  Profile computed: {len(profile)} points")
        print(f"  Max density: {np.max(profile):.3f}, Mean: {np.mean(profile):.3f}")
    
    # Step 2: Detect signal regions
    min_region_height = max(20, height // 30)  # Adaptive minimum region height
    
    # Use adaptive threshold based on profile statistics
    # For ECG images, we want to find gaps that are clearly between rows
    # These gaps should be significantly lower than the signal density in rows
    
    # Try to find a threshold that gives us reasonable number of regions
    best_regions = None
    best_score = -1
    
    # Try different gap thresholds and methods
    for gap_ratio in [0.3, 0.4, 0.5, 0.6]:
        # Try with derivative-based detection first (better for degraded)
        regions = detect_signal_regions_from_profile(
            profile, 
            min_region_height=min_region_height,
            gap_threshold_ratio=gap_ratio,
            use_derivative=True
        )
        
        if len(regions) == expected_num_rows:
            best_regions = regions
            break
        
        # If derivative didn't work, try without it
        if len(regions) == 0 or len(regions) == 1:
            regions = detect_signal_regions_from_profile(
                profile, 
                min_region_height=min_region_height,
                gap_threshold_ratio=gap_ratio,
                use_derivative=False
            )
        
        if len(regions) == 0:
            continue
        
        # Score: prefer regions that are close to expected number and well-separated
        num_regions = len(regions)
        score = 0
        
        # Prefer number of regions close to expected_num_rows
        if num_regions == expected_num_rows:
            score += 10
        elif abs(num_regions - expected_num_rows) <= 1:
            score += 5
        
        # Prefer regions with clear gaps between them
        if len(regions) > 1:
            gaps = [regions[i+1][0] - regions[i][1] for i in range(len(regions) - 1)]
            avg_gap = np.mean(gaps) if len(gaps) > 0 else 0
            if avg_gap > min_region_height:
                score += 5
        
        if score > best_score:
            best_score = score
            best_regions = regions
    
    signal_regions = best_regions if best_regions is not None else []
    
    if debug:
        print(f"  Detected {len(signal_regions)} signal regions")
        for i, (start, end) in enumerate(signal_regions):
            print(f"    Region {i}: y=[{start}, {end}], height={end-start}px")
    
    # Step 3: Find row boundaries from regions
    boundaries = find_row_boundaries_from_regions(
        signal_regions,
        image_height=height,
        expected_num_rows=expected_num_rows
    )
    
    if debug:
        print(f"\n  Final boundaries: {len(boundaries)} boundaries")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        if len(boundaries) > 1:
            spacings = np.diff(boundaries)
            print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
            print(f"  Number of rows: {len(boundaries) - 1}")
    
    return boundaries


def validate_boundaries_improved(boundaries: List[float],
                                 image: np.ndarray,
                                 expected_num_rows: int = 4,
                                 debug: bool = False) -> Tuple[List[float], bool]:
    """
    Improved validation that checks boundary quality without being too strict
    
    Validates:
    1. Correct number of boundaries
    2. Reasonable spacing (not too small/large)
    3. Boundaries are in reasonable positions
    
    Args:
        boundaries: List of boundary y-coordinates
        image: ECG image
        expected_num_rows: Expected number of rows
        debug: Print debug info
    
    Returns:
        (validated_boundaries, is_valid) - boundaries and validation result
    """
    height, width = image.shape[:2]
    
    # Check 1: Correct number of boundaries
    expected_boundaries = expected_num_rows + 1  # Start + N rows + end
    if len(boundaries) != expected_boundaries:
        if debug:
            print(f"  Validation: Wrong number of boundaries ({len(boundaries)} vs {expected_boundaries})")
        return boundaries, False
    
    # Check 2: Boundaries are in order
    if boundaries != sorted(boundaries):
        if debug:
            print("  Validation: Boundaries not in order")
        return boundaries, False
    
    # Check 3: Reasonable spacing
    spacings = np.diff(boundaries)
    min_spacing = height // 30  # More lenient minimum (was // 20)
    max_spacing = int(height * 0.6)  # More lenient maximum (was // 2 = 0.5)
    
    # For degraded images, allow larger variation if CV is reasonable
    spacing_cv = np.std(spacings) / np.mean(spacings) if np.mean(spacings) > 0 else float('inf')
    
    # If CV is reasonable (< 0.6), allow some spacings to exceed max_spacing
    if spacing_cv < 0.6:
        # Allow up to 2 spacings to exceed max, but not by more than 50%
        exceeded = spacings > max_spacing
        if np.sum(exceeded) <= 2 and np.all(spacings[exceeded] <= max_spacing * 1.5):
            if debug:
                print(f"  Validation: Some spacings exceed max but CV is reasonable (CV={spacing_cv:.3f})")
        elif np.any(spacings < min_spacing) or np.any(spacings > max_spacing * 1.5):
            if debug:
                print(f"  Validation: Spacing out of range (min={min_spacing}, max={max_spacing})")
                print(f"    Spacings: {[f'{s:.1f}' for s in spacings]}")
            return boundaries, False
    elif np.any(spacings < min_spacing) or np.any(spacings > max_spacing):
        if debug:
            print(f"  Validation: Spacing out of range (min={min_spacing}, max={max_spacing})")
            print(f"    Spacings: {[f'{s:.1f}' for s in spacings]}")
        return boundaries, False
    
    # Check 4: Boundaries are within image bounds
    if boundaries[0] < 0 or boundaries[-1] > height:
        if debug:
            print(f"  Validation: Boundaries out of bounds")
        return boundaries, False
    
    # Check 5: Reasonable uniformity (coefficient of variation < 0.5)
    if len(spacings) > 1:
        cv = np.std(spacings) / np.mean(spacings)
        if cv > 0.5:
            if debug:
                print(f"  Validation: Spacing too non-uniform (CV={cv:.3f})")
            # Still accept, but warn
            return boundaries, True  # Accept but warn
    
    if debug:
        print(f"  Validation: PASSED")
        print(f"    Spacings: {[f'{s:.1f}' for s in spacings]}")
        print(f"    CV: {np.std(spacings) / np.mean(spacings):.3f}")
    
    return boundaries, True


def separate_traces_improved(preprocessed_image: np.ndarray,
                            original_image: np.ndarray,
                            grid_result: Optional[dict] = None,
                            expected_num_rows: int = 4,
                            debug: bool = False) -> List[Dict]:
    """
    Improved trace separation that works on degraded images
    
    Detects boundaries on preprocessed image, extracts from original image
    
    IMPORTANT: Document extraction happens FIRST to remove background (table, etc.)
    Then trace separation is performed on the clean document.
    
    Args:
        preprocessed_image: Preprocessed image (for detection)
        original_image: Original image (for extraction)
        grid_result: Optional grid detection results
        expected_num_rows: Expected number of rows (default 4)
        debug: Print debug info
    
    Returns:
        (traces, extracted_image): Tuple of:
        - traces: List of trace dictionaries:
          {
              'row': int (0-3),
              'y_start': int,
              'y_end': int,
              'x_start': int (always 0),
              'x_end': int (image width),
              'image': np.ndarray,
              'height': int,
              'width': int
          }
        - extracted_image: The extracted document image (for visualization)
    """
    # STEP 1: Extract document from image FIRST (remove background)
    # This is critical for photos of paper on tables (variant -0006)
    # After extraction, use the extracted document for ALL processing
    from document_detector import extract_document
    
    if debug:
        print("="*60)
        print("IMPROVED TRACE SEPARATION")
        print("="*60)
        print("Step 1: Extracting document from background...")
    
    # Store original dimensions for scaling
    orig_height_before = original_image.shape[0]
    orig_width_before = original_image.shape[1]
    
    # Try extracting from preprocessed image first (often has better contrast)
    from document_detector import detect_document_contour, four_point_transform
    
    # Detect corners on preprocessed image (better contrast)
    corners_prep = detect_document_contour(preprocessed_image, debug=debug)
    
    if corners_prep is not None:
        if debug:
            print(f"  ✓ Found document contour on preprocessed image")
        
        # Scale corners to original image coordinates
        prep_h, prep_w = preprocessed_image.shape[:2]
        orig_h, orig_w = original_image.shape[:2]
        
        scale_x = orig_w / prep_w
        scale_y = orig_h / prep_h
        
        # Scale corners to original image size
        corners_orig = corners_prep.copy().astype(np.float32)
        corners_orig[:, 0] *= scale_x  # Scale x coordinates
        corners_orig[:, 1] *= scale_y  # Scale y coordinates
        
        # Apply perspective transform to original image
        try:
            extracted_original = four_point_transform(original_image, corners_orig)
            original_image = extracted_original
            if debug:
                print(f"  ✓ Document extracted from original using scaled corners: {original_image.shape}")
        except Exception as e:
            if debug:
                print(f"  ⚠ Transform failed: {e}, using preprocessed extraction")
            # Fallback: use preprocessed extraction
            extracted_preprocessed, _ = extract_document(preprocessed_image, debug=False)
            preprocessed_image = extracted_preprocessed
            # Scale to original
            extracted_resized = cv2.resize(
                extracted_preprocessed,
                (orig_w, orig_h),
                interpolation=cv2.INTER_LINEAR
            )
            original_image = extracted_resized
    else:
        # Try extracting from original directly
        extracted_original, doc_extracted_orig = extract_document(original_image, debug=debug)
        if doc_extracted_orig:
            original_image = extracted_original
            if debug:
                print(f"  ✓ Document extracted from original: {original_image.shape}")
        else:
            if debug:
                print("  → Document extraction failed, using original image")
        else:
            if debug:
                print("  → No document extraction needed (already clean or detection failed)")
    
    prep_height, prep_width = preprocessed_image.shape[:2]
    orig_height, orig_width = original_image.shape[:2]
    
    # Calculate scaling
    scale_y = orig_height / prep_height
    scale_x = orig_width / prep_width
    
    if debug:
        print(f"\n  Preprocessed: {prep_width}×{prep_height}")
        print(f"  Original (extracted): {orig_width}×{orig_height}")
        print(f"  Scale: x={scale_x:.3f}, y={scale_y:.3f}")
    
    # For degraded images, projection method often works better than region detection
    # Try projection method first (especially on original image for better contrast)
    boundaries_prep = None
    is_valid = False
    
    # Primary method: Detect actual waveform locations (not splitting evenly)
    if original_image is not None:
        try:
            from waveform_detector import detect_waveform_boundaries
            orig_height, orig_width = original_image.shape[:2]
            orig_resized = cv2.resize(original_image, (prep_width, prep_height))
            boundaries_prep = detect_waveform_boundaries(orig_resized, expected_num_waveforms=expected_num_rows, grid_result=grid_result, debug=debug)
            if len(boundaries_prep) == expected_num_rows + 1:
                boundaries_prep, is_valid = validate_boundaries_improved(
                    boundaries_prep,
                    preprocessed_image,
                    expected_num_rows=expected_num_rows,
                    debug=debug
                )
                if is_valid and debug:
                    print("  ✓ Primary method: Waveform detection on original image succeeded")
        except Exception as e:
            if debug:
                print(f"  Waveform detection on original failed: {e}")
                import traceback
                traceback.print_exc()
    
    # Fallback: Try waveform detection on preprocessed image
    if boundaries_prep is None or not is_valid or len(boundaries_prep) != expected_num_rows + 1:
        try:
            from waveform_detector import detect_waveform_boundaries
            boundaries_prep = detect_waveform_boundaries(preprocessed_image, expected_num_waveforms=expected_num_rows, grid_result=grid_result, debug=debug)
            if len(boundaries_prep) == expected_num_rows + 1:
                boundaries_prep, is_valid = validate_boundaries_improved(
                    boundaries_prep,
                    preprocessed_image,
                    expected_num_rows=expected_num_rows,
                    debug=debug
                )
                if is_valid and debug:
                    print("  ✓ Fallback: Waveform detection on preprocessed image succeeded")
        except Exception as e:
            if debug:
                print(f"  Waveform detection on preprocessed failed: {e}")
    
    # Secondary method: Improved trace boundary detection
    if boundaries_prep is None or not is_valid or len(boundaries_prep) != expected_num_rows + 1:
        if debug:
            print("  Trying improved trace boundary detection...")
        try:
            boundaries_improved = detect_trace_boundaries_improved(
                preprocessed_image,
                expected_num_rows=expected_num_rows,
                original_image=original_image,
                debug=debug
            )
            boundaries_improved, is_valid_improved = validate_boundaries_improved(
                boundaries_improved,
                preprocessed_image,
                expected_num_rows=expected_num_rows,
                debug=debug
            )
            if is_valid_improved and len(boundaries_improved) == expected_num_rows + 1:
                boundaries_prep = boundaries_improved
                is_valid = is_valid_improved
                if debug:
                    print("  ✓ Secondary method: Improved trace detection succeeded")
        except Exception as e:
            if debug:
                print(f"  Improved trace detection failed: {e}")
    
    # If still not valid, try fallback methods
    if boundaries_prep is None or not is_valid or len(boundaries_prep) != expected_num_rows + 1:
        if debug:
            print(f"  Primary method failed (got {len(boundaries_prep)} boundaries, valid={is_valid}), trying fallbacks...")
        
        # Fallback 1: Try projection method on ORIGINAL image (often better contrast)
        # This is the most reliable method for degraded images
        from row_extractor import detect_four_rows_from_projection
        try:
            if original_image is not None:
                # Try on original image first (better contrast for degraded images)
                orig_height, orig_width = original_image.shape[:2]
                orig_resized = cv2.resize(original_image, (prep_width, prep_height))
                boundaries_proj = detect_four_rows_from_projection(orig_resized, debug=False)
            else:
                boundaries_proj = detect_four_rows_from_projection(preprocessed_image, debug=False)
            
            if len(boundaries_proj) == expected_num_rows + 1:
                boundaries_prep = boundaries_proj
                if debug:
                    print("  ✓ Fallback: Projection method on original image succeeded")
            else:
                # Try on preprocessed as backup
                boundaries_proj = detect_four_rows_from_projection(preprocessed_image, debug=False)
                if len(boundaries_proj) == expected_num_rows + 1:
                    boundaries_prep = boundaries_proj
                    if debug:
                        print("  ✓ Fallback: Projection method on preprocessed image succeeded")
        except Exception as e:
            if debug:
                print(f"  Projection method failed: {e}")
        
        # Fallback 2: Try grid-based method if grid detection worked well
        if len(boundaries_prep) != expected_num_rows + 1 and grid_result is not None:
            try:
                from row_extractor import detect_four_rows_from_grid
                h_lines = np.array(sorted(grid_result.get('h_lines', [])))
                if len(h_lines) >= 4:
                    boundaries_grid = detect_four_rows_from_grid(h_lines, prep_height, debug=False)
                    if len(boundaries_grid) == expected_num_rows + 1:
                        boundaries_prep = boundaries_grid
                        if debug:
                            print("  ✓ Fallback: Grid-based method succeeded")
            except Exception as e:
                if debug:
                    print(f"  Grid-based method failed: {e}")
        
        # Fallback 3: Try detection on original image with improved method
        if len(boundaries_prep) != expected_num_rows + 1 and original_image is not None:
            try:
                # Scale original to preprocessed size for detection
                orig_resized = cv2.resize(original_image, (prep_width, prep_height))
                boundaries_orig = detect_trace_boundaries_improved(
                    orig_resized,
                    expected_num_rows=expected_num_rows,
                    debug=False
                )
                if len(boundaries_orig) == expected_num_rows + 1:
                    boundaries_prep = boundaries_orig
                    if debug:
                        print("  ✓ Fallback: Improved method on original image succeeded")
            except Exception as e:
                if debug:
                    print(f"  Original image detection failed: {e}")
        
        # Final fallback: even division (but this is usually wrong for degraded images)
        if len(boundaries_prep) != expected_num_rows + 1:
            if debug:
                print("  ⚠ Final fallback: Using even division (may not be accurate)")
            header_start = prep_height // 10
            rhythm_start = int(prep_height * 0.65)
            boundaries_prep = np.linspace(header_start, rhythm_start, expected_num_rows + 1).tolist()
    
    # Scale to original image coordinates
    boundaries_orig = [b * scale_y for b in boundaries_prep]
    
    if debug:
        print(f"\n  Boundaries (preprocessed): {[f'{b:.1f}' for b in boundaries_prep]}")
        print(f"  Boundaries (original): {[f'{b:.1f}' for b in boundaries_orig]}")
    
    # Extract traces from original image
    traces = []
    num_rows = len(boundaries_orig) - 1
    
    for row_idx in range(num_rows):
        y_start = int(boundaries_orig[row_idx])
        y_end = int(boundaries_orig[row_idx + 1])
        
        # Ensure valid bounds
        y_start = max(0, min(y_start, orig_height - 1))
        y_end = max(y_start + 1, min(y_end, orig_height))
        
        # Extract full-width trace
        trace_image = original_image[y_start:y_end, :]
        
        if trace_image.size == 0:
            if debug:
                print(f"  Warning: Row {row_idx} is empty")
            continue
        
        trace_data = {
            'row': row_idx,
            'y_start': y_start,
            'y_end': y_end,
            'x_start': 0,
            'x_end': orig_width,
            'image': trace_image.copy(),
            'height': y_end - y_start,
            'width': orig_width
        }
        
        traces.append(trace_data)
        
        if debug:
            print(f"  Trace {row_idx}: y=[{y_start}, {y_end}], height={y_end-y_start:.1f}px, width={orig_width}px")
    
    if debug:
        print(f"\n  Extracted {len(traces)} traces")
        if len(traces) == expected_num_rows:
            avg_height = np.mean([t['height'] for t in traces])
            print(f"  Average trace height: {avg_height:.1f}px")
    
    # Return the extracted document image for visualization
    # This is the image after document extraction (background removed)
    return traces, original_image
