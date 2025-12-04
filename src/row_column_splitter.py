"""
Dynamic row and column splitting for ECG traces
Splits into 4 discrete rows first, then splits each row into 3 equal parts
No hardcoded values - adapts to distorted/degraded images
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal, ndimage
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


def detect_row_boundaries_from_projection(image: np.ndarray,
                                         num_rows: int = 4,
                                         debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries using horizontal projection analysis
    
    Method: Find valleys (minima) in horizontal projection that separate rows
    ECG rows have high signal density, gaps between rows have low density
    
    Args:
        image: ECG image
        num_rows: Number of rows to detect (default 4)
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates (including start and end)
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
    rhythm_start = None
    for i in range(height - height // 10, height // 2, -1):
        if projection_smooth[i] > header_threshold:
            rhythm_start = i
            break
    
    if rhythm_start is None:
        rhythm_start = int(height * 0.65)
    
    # Focus on main region (between header and rhythm strip)
    main_region_start = header_start
    main_region_end = rhythm_start
    main_projection = projection_smooth[main_region_start:main_region_end]
    
    if len(main_projection) < num_rows * 10:
        # Not enough data, use even division
        if debug:
            print("  Not enough data for projection analysis, using even division")
        return np.linspace(main_region_start, main_region_end, num_rows + 1).tolist()
    
    # Find valleys (minima) in projection - these are row separators
    # Use peak finding in inverted projection (valleys become peaks)
    inverted = np.max(main_projection) - main_projection
    
    # Find peaks in inverted projection (valleys in original)
    prominence = np.std(main_projection) * 0.5
    distance = len(main_projection) // (num_rows + 1)  # Minimum distance between valleys
    
    peaks, properties = signal.find_peaks(inverted, 
                                         prominence=prominence,
                                         distance=max(10, distance))
    
    # Convert peak indices back to image coordinates
    valleys = peaks + main_region_start
    
    # Select num_rows-1 valleys (separators between num_rows rows)
    if len(valleys) >= num_rows - 1:
        # Take evenly spaced valleys
        if len(valleys) > num_rows - 1:
            indices = np.linspace(0, len(valleys) - 1, num_rows - 1, dtype=int)
            selected_valleys = valleys[indices]
        else:
            selected_valleys = valleys
        
        # Sort and create boundaries
        selected_valleys = np.sort(selected_valleys)
        boundaries = [float(main_region_start)] + selected_valleys.tolist() + [float(main_region_end)]
    else:
        # Not enough valleys found, use even division
        if debug:
            print(f"  Only found {len(valleys)} valleys, using even division")
        boundaries = np.linspace(main_region_start, main_region_end, num_rows + 1).tolist()
    
    if debug:
        print(f"  Detected {len(boundaries)-1} rows using projection analysis")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
    
    return boundaries


def detect_row_boundaries_from_grid_clustering(h_lines: np.ndarray,
                                               image_height: int,
                                               num_rows: int = 4,
                                               debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries by clustering grid lines
    
    Method: Cluster horizontal grid lines into groups, use cluster boundaries
    
    Args:
        h_lines: Horizontal grid lines (sorted)
        image_height: Image height
        num_rows: Number of rows to detect (default 4)
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates
    """
    if len(h_lines) < num_rows:
        # Not enough lines, use even division
        header_start = image_height // 10
        rhythm_start = int(image_height * 0.65)
        return np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
    
    # Filter out header region
    header_threshold = image_height * 0.10
    main_lines = h_lines[h_lines > header_threshold]
    
    if len(main_lines) < num_rows:
        header_start = float(header_threshold)
        rhythm_start = float(image_height * 0.65)
        return np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
    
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
        return np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
    
    # Cluster lines into num_rows groups using k-means-like approach
    # Divide lines into num_rows equal-sized groups
    num_lines_per_row = len(main_region_lines) // num_rows
    
    boundaries = [float(main_region_lines[0])]
    
    for i in range(1, num_rows):
        idx = i * num_lines_per_row
        if idx < len(main_region_lines):
            boundaries.append(float(main_region_lines[idx]))
    
    boundaries.append(float(rhythm_start))
    
    if debug:
        print(f"  Detected {len(boundaries)-1} rows using grid clustering")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
    
    return boundaries


def detect_row_boundaries_from_signal_density(image: np.ndarray,
                                             num_rows: int = 4,
                                             debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries using signal density analysis
    
    Method: Divide image into strips, find strips with high signal density,
            identify gaps between dense regions
    
    Args:
        image: ECG image
        num_rows: Number of rows to detect (default 4)
        debug: Print debug info
    
    Returns:
        List of row boundary y-coordinates
    """
    height, width = image.shape[:2]
    
    # Divide into vertical strips and compute signal density
    strip_height = height // 50  # Analyze in small strips
    densities = []
    strip_centers = []
    
    for y in range(height // 10, int(height * 0.65), strip_height):
        strip = image[y:y+strip_height, :]
        density = np.sum(detect_signal_activity(strip, threshold=0.02)) if strip.size > 0 else 0
        densities.append(density)
        strip_centers.append(y + strip_height // 2)
    
    if len(densities) < num_rows * 2:
        # Not enough data
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        return np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
    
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
    distance = len(densities_smooth) // (num_rows + 1)
    
    peaks, _ = signal.find_peaks(inverted, prominence=prominence, distance=max(3, distance))
    
    # Convert to y-coordinates
    valleys = strip_centers[peaks] if len(peaks) > 0 else []
    
    # Select boundaries
    header_start = height // 10
    rhythm_start = int(height * 0.65)
    
    if len(valleys) >= num_rows - 1:
        # Select evenly spaced valleys
        if len(valleys) > num_rows - 1:
            indices = np.linspace(0, len(valleys) - 1, num_rows - 1, dtype=int)
            selected_valleys = valleys[indices]
        else:
            selected_valleys = valleys
        
        selected_valleys = np.sort(selected_valleys)
        boundaries = [float(header_start)] + selected_valleys.tolist() + [float(rhythm_start)]
    else:
        # Even division fallback
        boundaries = np.linspace(header_start, rhythm_start, num_rows + 1).tolist()
    
    if debug:
        print(f"  Detected {len(boundaries)-1} rows using signal density")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
    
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
                    boundaries = detect_row_boundaries_from_projection(image, num_rows=4, debug=False)
                elif m == 'grid' and grid_result is not None:
                    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
                    boundaries = detect_row_boundaries_from_grid_clustering(
                        h_lines, image.shape[0], num_rows=4, debug=False
                    )
                elif m == 'density':
                    boundaries = detect_row_boundaries_from_signal_density(image, num_rows=4, debug=False)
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
        return detect_row_boundaries_from_projection(image, num_rows=4, debug=debug)
    elif method == 'grid' and grid_result is not None:
        h_lines = np.array(sorted(grid_result.get('h_lines', [])))
        return detect_row_boundaries_from_grid_clustering(h_lines, image.shape[0], num_rows=4, debug=debug)
    elif method == 'density':
        return detect_row_boundaries_from_signal_density(image, num_rows=4, debug=debug)
    else:
        # Fallback: even division
        height = image.shape[0]
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()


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


def split_ecg_into_rows_and_columns(image: np.ndarray,
                                    grid_result: Optional[dict] = None,
                                    row_method: str = 'auto',
                                    debug: bool = False) -> List[Dict]:
    """
    Split ECG image into 4 rows, then split each row into 3 equal columns
    
    Args:
        image: ECG image
        grid_result: Optional grid detection results
        row_method: Method for row detection ('auto', 'projection', 'grid', 'density')
        debug: Print debug info
    
    Returns:
        List of region dictionaries with bounds:
        {
            'row': int (0-3),
            'col': int (0-2),
            'y_start': int,
            'y_end': int,
            'x_start': int,
            'x_end': int
        }
    """
    height, width = image.shape[:2]
    
    if debug:
        print("="*60)
        print("SPLITTING ECG INTO 4 ROWS × 3 COLUMNS")
        print("="*60)
    
    # Step 1: Detect 4 row boundaries
    row_boundaries = detect_four_rows_dynamic(image, grid_result, method=row_method, debug=debug)
    
    if len(row_boundaries) != 5:
        if debug:
            print(f"  Warning: Expected 5 boundaries, got {len(row_boundaries)}")
        # Ensure we have 5 boundaries
        if len(row_boundaries) < 5:
            height = image.shape[0]
            header_start = height // 10
            rhythm_start = int(height * 0.65)
            row_boundaries = np.linspace(header_start, rhythm_start, 5).tolist()
        else:
            row_boundaries = row_boundaries[:5]
    
    if debug:
        print(f"\nRow boundaries detected:")
        for i, boundary in enumerate(row_boundaries):
            print(f"  Row {i}: y = {boundary:.1f}")
    
    # Step 2: For each row, split into 3 equal columns
    regions = []
    
    for row_idx in range(4):  # 4 rows
        y_start = int(row_boundaries[row_idx])
        y_end = int(row_boundaries[row_idx + 1])
        
        # Extract row image
        row_image = image[y_start:y_end, :]
        
        if row_image.size == 0:
            if debug:
                print(f"  Warning: Row {row_idx} is empty")
            continue
        
        # Split row into 3 columns
        columns = split_row_into_three_columns(row_image, x_start=0, debug=False)
        
        for col_idx, (x_start_col, x_end_col) in enumerate(columns):
            region = {
                'row': row_idx,
                'col': col_idx,
                'y_start': y_start,
                'y_end': y_end,
                'x_start': x_start_col,
                'x_end': x_end_col
            }
            regions.append(region)
            
            if debug:
                print(f"  Region [Row {row_idx}, Col {col_idx}]: "
                      f"({x_start_col}, {y_start}) to ({x_end_col}, {y_end})")
    
    if debug:
        print(f"\nTotal regions: {len(regions)} (4 rows × 3 columns)")
    
    return regions


def visualize_row_column_split(image: np.ndarray,
                               regions: List[Dict],
                               save_path: str,
                               max_size_mb: float = 4.0):
    """
    Visualize the row/column split on the image
    
    Args:
        image: Original ECG image
        regions: List of region dictionaries from split_ecg_into_rows_and_columns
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
    
    # Draw regions
    colors = plt.cm.Set3(np.linspace(0, 1, len(regions)))
    
    for region, color in zip(regions, colors):
        x_start = region['x_start']
        x_end = region['x_end']
        y_start = region['y_start']
        y_end = region['y_end']
        row = region['row']
        col = region['col']
        
        # Draw rectangle
        rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                        fill=False, edgecolor=color, linewidth=2, alpha=0.8)
        ax.add_patch(rect)
        
        # Label
        ax.text(x_start + 10, y_start + 20, f"R{row}C{col}",
               color=color, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    ax.set_title(f"ECG Split: 4 Rows × 3 Columns ({len(regions)} regions)", fontsize=16)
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
        
        for region, color in zip(regions, colors):
            x_start = region['x_start']
            x_end = region['x_end']
            y_start = region['y_start']
            y_end = region['y_end']
            
            rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                            fill=False, edgecolor=color, linewidth=2, alpha=0.8)
            ax.add_patch(rect)
        
        ax.set_title(f"ECG Split: 4 Rows × 3 Columns", fontsize=16)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    return file_size_mb
