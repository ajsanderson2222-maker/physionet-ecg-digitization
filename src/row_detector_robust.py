"""
Robust row detection using grid line clustering with validation
Works on both clean (0001) and degraded images (0005-0012)
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal, cluster
from lead_detection_layout import detect_signal_activity


def compute_signal_density_horizontal(image: np.ndarray, 
                                      y: int, 
                                      window_height: int = 10) -> float:
    """
    Compute signal density in a horizontal strip around y-coordinate
    
    Args:
        image: ECG image
        y: Y-coordinate to check
        window_height: Height of strip to analyze
    
    Returns:
        Signal density (0.0 to 1.0)
    """
    height, width = image.shape[:2]
    
    # Extract horizontal strip
    y_start = max(0, y - window_height // 2)
    y_end = min(height, y + window_height // 2)
    strip = image[y_start:y_end, :]
    
    if strip.size == 0:
        return 0.0
    
    # Convert to grayscale if needed
    if len(strip.shape) == 3:
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    else:
        gray = strip.copy()
    
    # Compute density of dark pixels (ECG signal)
    dark_pixels = np.sum(gray < 200)
    total_pixels = gray.size
    density = dark_pixels / total_pixels if total_pixels > 0 else 0.0
    
    return density


def validate_boundary_in_gap(boundary_y: float, 
                              image: np.ndarray,
                              window_height: int = 20,
                              relative_threshold: bool = True) -> Tuple[bool, float]:
    """
    Validate that a boundary is in a gap (low signal density), not cutting through waveforms
    
    Uses relative comparison: boundary should have lower density than surrounding areas
    
    Args:
        boundary_y: Y-coordinate of boundary to validate
        image: ECG image
        window_height: Height of window to check around boundary
        relative_threshold: If True, compare to surrounding areas (adaptive)
    
    Returns:
        (is_valid, density) - True if boundary is in a gap, signal density at boundary
    """
    height, width = image.shape[:2]
    boundary_y = int(boundary_y)
    
    # Compute density at boundary
    density_at_boundary = compute_signal_density_horizontal(image, boundary_y, window_height)
    
    if relative_threshold:
        # Compare to densities above and below
        check_height = window_height * 3
        
        # Density above boundary
        y_above = max(0, boundary_y - check_height)
        density_above = compute_signal_density_horizontal(image, y_above, check_height)
        
        # Density below boundary
        y_below = min(height - 1, boundary_y + check_height)
        density_below = compute_signal_density_horizontal(image, y_below, check_height)
        
        # Boundary should be in a gap: lower density than surrounding areas
        avg_surrounding = (density_above + density_below) / 2.0
        is_valid = density_at_boundary < avg_surrounding * 0.8  # 20% lower than surrounding
    else:
        # Absolute threshold (for original images)
        gap_threshold = 0.15
        is_valid = density_at_boundary < gap_threshold
    
    return is_valid, density_at_boundary


def cluster_grid_lines(h_lines: np.ndarray,
                      image_height: int,
                      min_gap_ratio: float = 0.03) -> List[float]:
    """
    Cluster horizontal grid lines into row groups and find boundaries
    
    Uses statistical analysis to find gaps that are significantly larger than typical spacing
    
    Args:
        h_lines: Horizontal grid lines (sorted)
        image_height: Image height
        min_gap_ratio: Minimum gap between clusters as ratio of image height
    
    Returns:
        List of boundary y-coordinates between row clusters
    """
    if len(h_lines) < 4:
        return []
    
    # Calculate gaps between consecutive lines
    gaps = np.diff(h_lines)
    
    if len(gaps) == 0:
        return []
    
    # Statistical approach: find gaps that are outliers (much larger than median)
    median_gap = np.median(gaps)
    std_gap = np.std(gaps)
    
    # Use adaptive threshold: gaps that are significantly larger than typical
    # Try multiple thresholds
    thresholds = [
        median_gap * 3.0,  # 3x median
        median_gap * 2.5,  # 2.5x median
        median_gap * 2.0,  # 2x median
        image_height * min_gap_ratio  # Absolute minimum
    ]
    
    large_gaps = None
    for threshold in thresholds:
        large_gaps = gaps > threshold
        if np.any(large_gaps):
            break
    
    if large_gaps is None or not np.any(large_gaps):
        # Fallback: use top N largest gaps (for N rows)
        # Assume 3-4 rows, so need 2-3 boundaries
        num_boundaries = min(3, len(gaps))
        if num_boundaries > 0:
            gap_indices = np.argsort(gaps)[-num_boundaries:]
            large_gaps = np.zeros(len(gaps), dtype=bool)
            large_gaps[gap_indices] = True
    
    # Find boundaries (midpoints of large gaps)
    boundaries = []
    for i, is_large in enumerate(large_gaps):
        if is_large:
            # Boundary is midpoint of gap
            boundary = h_lines[i] + gaps[i] / 2.0
            boundaries.append(boundary)
    
    return sorted(boundaries)


def detect_rows_from_grid_clustering(image: np.ndarray,
                                    grid_result: dict,
                                    debug: bool = False) -> List[float]:
    """
    Detect row boundaries by clustering grid lines
    
    Args:
        image: ECG image
        grid_result: Grid detection results with h_lines
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates
    """
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    
    if len(h_lines) < 4:
        if debug:
            print(f"  Not enough grid lines ({len(h_lines)}) for clustering")
        return []
    
    height, width = image.shape[:2]
    
    # Filter out header region (top 10%)
    header_threshold = height * 0.10
    main_lines = h_lines[h_lines > header_threshold]
    
    if len(main_lines) < 3:
        if debug:
            print(f"  Not enough lines after header filter ({len(main_lines)})")
        # Use all lines if not enough after filtering
        main_lines = h_lines
    
    # Don't filter rhythm strip - include all lines for clustering
    main_region_lines = main_lines
    
    # Cluster lines to find row boundaries
    boundaries = cluster_grid_lines(main_region_lines, height, min_gap_ratio=0.03)
    
    if debug:
        print(f"  Grid clustering found {len(boundaries)} boundaries")
        if len(boundaries) > 0:
            print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
    
    return boundaries


def validate_row_boundaries(boundaries: List[float],
                            image: np.ndarray,
                            debug: bool = False,
                            strict: bool = False) -> List[float]:
    """
    Validate that boundaries are in gaps (not cutting waveforms)
    
    Args:
        boundaries: List of boundary y-coordinates
        image: ECG image
        debug: Print debug info
        strict: If False, use relative validation (more lenient for preprocessed images)
    
    Returns:
        List of validated boundaries
    """
    validated = []
    
    for boundary in boundaries:
        is_valid, density = validate_boundary_in_gap(boundary, image, relative_threshold=not strict)
        
        if is_valid:
            validated.append(boundary)
            if debug:
                print(f"  Boundary {boundary:.1f}: VALID (density={density:.3f})")
        else:
            if debug:
                print(f"  Boundary {boundary:.1f}: INVALID (density={density:.3f})")
            # For preprocessed images, be more lenient - accept if not too dense
            if not strict and density < 0.5:  # Less than 50% density is probably okay
                validated.append(boundary)
                if debug:
                    print(f"    → Accepted anyway (lenient mode)")
    
    return validated


def detect_rows_dynamic_from_signal(image: np.ndarray,
                                   grid_result: Optional[dict] = None,
                                   debug: bool = False) -> List[float]:
    """
    Dynamically detect number of rows using signal density analysis
    
    Args:
        image: ECG image
        grid_result: Optional grid detection results
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates
    """
    height, width = image.shape[:2]
    
    # Divide into horizontal strips and compute signal density
    strip_height = max(10, height // 100)
    densities = []
    strip_centers = []
    
    # Scan main region (skip header and bottom)
    scan_start = height // 10
    scan_end = int(height * 0.70)
    
    for y in range(scan_start, scan_end, strip_height):
        strip = image[y:min(y + strip_height, height), :]
        if strip.size == 0:
            continue
        
        # Compute signal density
        density = compute_signal_density_horizontal(image, y, strip_height)
        densities.append(density)
        strip_centers.append(y)
    
    if len(densities) < 10:
        return []
    
    densities = np.array(densities)
    strip_centers = np.array(strip_centers)
    
    # Smooth densities
    if len(densities) > 5:
        window = min(5, len(densities) // 2 * 2 + 1)
        densities_smooth = signal.savgol_filter(densities, window, 2)
    else:
        densities_smooth = densities
    
    # Find valleys (low density = gaps between rows)
    inverted = np.max(densities_smooth) - densities_smooth
    prominence = np.std(densities_smooth) * 0.3
    distance = len(densities_smooth) // 10  # Minimum distance between valleys
    
    peaks, properties = signal.find_peaks(inverted, 
                                         prominence=prominence,
                                         distance=max(3, distance))
    
    # Convert to y-coordinates
    valleys = strip_centers[peaks] if len(peaks) > 0 else []
    
    # Filter valleys to only include those in actual gaps
    validated_valleys = []
    for valley in valleys:
        is_valid, density = validate_boundary_in_gap(valley, image)
        if is_valid:
            validated_valleys.append(valley)
    
    if debug:
        print(f"  Signal density found {len(validated_valleys)} validated boundaries")
        if len(validated_valleys) > 0:
            print(f"  Boundaries: {[f'{b:.1f}' for b in validated_valleys]}")
    
    return validated_valleys


def detect_rows_robust_with_validation(preprocessed_image: np.ndarray,
                                      original_image: np.ndarray,
                                      grid_result: dict,
                                      debug: bool = False) -> List[float]:
    """
    Detect rows on preprocessed image, validate on original image
    """
    # Detect boundaries on preprocessed image
    boundaries = detect_rows_robust(preprocessed_image, grid_result, debug=debug)
    
    # Scale boundaries to original image for validation
    prep_height = preprocessed_image.shape[0]
    orig_height = original_image.shape[0]
    scale_y = orig_height / prep_height
    
    boundaries_orig = [b * scale_y for b in boundaries]
    
    # Validate on original image (where gaps are actually visible)
    validated_boundaries_orig = validate_row_boundaries(
        boundaries_orig, original_image, debug=debug, strict=False
    )
    
    # Scale back to preprocessed coordinates
    validated_boundaries_prep = [b / scale_y for b in validated_boundaries_orig]
    
    if debug:
        print(f"  Validated {len(validated_boundaries_prep)}/{len(boundaries)} boundaries on original image")
    
    return validated_boundaries_prep if len(validated_boundaries_prep) > 0 else boundaries


def detect_rows_robust(image: np.ndarray,
                      grid_result: dict,
                      debug: bool = False) -> List[float]:
    """
    Robust row detection using multiple methods
    
    Strategy:
    1. Try grid line clustering (most reliable if grid detection worked)
    2. Validate boundaries are in gaps
    3. Fallback to signal density if grid clustering fails
    4. Return validated boundaries
    
    Args:
        image: ECG image (preprocessed)
        grid_result: Grid detection results
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates (sorted)
    """
    height, width = image.shape[:2]
    
    if debug:
        print("="*60)
        print("ROBUST ROW DETECTION")
        print("="*60)
        print(f"  Image: {width}×{height}")
    
    # Method 1: Horizontal projection (works well on preprocessed images)
    boundaries_projection = []
    try:
        from row_extractor import detect_four_rows_from_projection
        boundaries_projection = detect_four_rows_from_projection(image, debug=False)
        if len(boundaries_projection) >= 2:
            if debug:
                print(f"  Projection method found {len(boundaries_projection)} boundaries")
    except Exception as e:
        if debug:
            print(f"  Projection method failed: {e}")
    
    # Method 2: Grid line clustering
    boundaries_grid = []
    try:
        boundaries_grid = detect_rows_from_grid_clustering(image, grid_result, debug=debug)
        # Don't validate on preprocessed (too strict), will validate on original later
    except Exception as e:
        if debug:
            print(f"  Grid clustering failed: {e}")
    
    # Method 3: Signal density (fallback)
    boundaries_density = []
    try:
        boundaries_density = detect_rows_dynamic_from_signal(image, grid_result, debug=debug)
    except Exception as e:
        if debug:
            print(f"  Signal density detection failed: {e}")
    
    # Choose best method: prefer projection (most reliable), then grid, then density
    if len(boundaries_projection) >= 2:
        boundaries = boundaries_projection
        method_used = "projection"
    elif len(boundaries_grid) >= 2:
        boundaries = boundaries_grid
        method_used = "grid_clustering"
    elif len(boundaries_density) >= 2:
        boundaries = boundaries_density
        method_used = "signal_density"
    else:
        # Fallback: even division
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        num_rows = 4  # Standard ECG has 4 rows
        boundaries = np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
        method_used = "fallback_even_division"
    
    # Sort and ensure boundaries are valid
    boundaries = sorted(boundaries)
    
    # Add header and rhythm boundaries if not present
    header_start = height // 10
    rhythm_start = int(height * 0.65)
    
    if len(boundaries) == 0 or boundaries[0] > header_start + 50:
        boundaries.insert(0, float(header_start))
    
    if len(boundaries) == 0 or boundaries[-1] < rhythm_start - 50:
        boundaries.append(float(rhythm_start))
    
    # Don't validate on preprocessed image - will validate on original image later
    # Preprocessed images have high density everywhere due to enhancement
    
    if debug:
        print(f"\n  Final boundaries ({method_used}): {len(boundaries)} boundaries")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        if len(boundaries) > 1:
            spacings = np.diff(boundaries)
            print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
            print(f"  Number of rows detected: {len(boundaries) - 1}")
    
    return boundaries


def extract_rows_from_boundaries(image: np.ndarray,
                                 boundaries: List[float],
                                 debug: bool = False) -> List[Dict]:
    """
    Extract row images from boundaries
    
    Args:
        image: ECG image
        boundaries: List of row boundary y-coordinates (sorted)
        debug: Print debug info
    
    Returns:
        List of row dictionaries
    """
    height, width = image.shape[:2]
    rows = []
    
    if len(boundaries) < 2:
        if debug:
            print("  Not enough boundaries to extract rows")
        return rows
    
    for row_idx in range(len(boundaries) - 1):
        y_start = int(boundaries[row_idx])
        y_end = int(boundaries[row_idx + 1])
        
        # Ensure valid bounds
        y_start = max(0, min(y_start, height - 1))
        y_end = max(y_start + 1, min(y_end, height))
        
        # Extract row
        row_image = image[y_start:y_end, :]
        
        if row_image.size == 0:
            continue
        
        row_data = {
            'row': row_idx,
            'y_start': y_start,
            'y_end': y_end,
            'x_start': 0,
            'x_end': width,
            'image': row_image.copy(),
            'height': y_end - y_start,
            'width': width
        }
        
        rows.append(row_data)
        
        if debug:
            print(f"  Row {row_idx}: y=[{y_start}, {y_end}], height={y_end-y_start:.1f}px")
    
    return rows
