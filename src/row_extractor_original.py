"""
Extract 4 full-width horizontal traces (rows) directly from original image
Uses minimal preprocessing - no resizing to preserve coordinate alignment
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from scipy import signal
from lead_detection_layout import detect_signal_activity


def compute_horizontal_projection_original(image: np.ndarray, 
                                          threshold: int = 200) -> np.ndarray:
    """
    Compute horizontal projection on original image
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


def detect_four_rows_from_projection_original(image: np.ndarray,
                                             debug: bool = False) -> List[float]:
    """
    Detect 4 row boundaries directly on original image using horizontal projection
    """
    height, width = image.shape[:2]
    
    # Compute horizontal projection
    projection = compute_horizontal_projection_original(image)
    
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
    
    if len(main_projection) < 40:
        # Not enough data, use even division
        if debug:
            print("  Not enough data for projection analysis, using even division")
        return np.linspace(main_region_start, main_region_end, 5).tolist()
    
    # Find valleys (minima) in projection - these are row separators
    inverted = np.max(main_projection) - main_projection
    
    # Find peaks in inverted projection (valleys in original)
    prominence = np.std(main_projection) * 0.5
    distance = len(main_projection) // 5  # For 4 rows
    
    peaks, properties = signal.find_peaks(inverted, 
                                         prominence=prominence,
                                         distance=max(10, distance))
    
    # Convert peak indices back to image coordinates
    valleys = peaks + main_region_start
    
    # Select 3 valleys (separators between 4 rows)
    if len(valleys) >= 3:
        # Take evenly spaced valleys
        if len(valleys) > 3:
            indices = np.linspace(0, len(valleys) - 1, 3, dtype=int)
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
        boundaries = np.linspace(main_region_start, main_region_end, 5).tolist()
    
    if debug:
        print(f"  Detected 4 rows using projection on original image")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        spacings = np.diff(boundaries)
        print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
    
    return boundaries


def detect_four_rows_from_signal_activity(image: np.ndarray,
                                          debug: bool = False) -> List[float]:
    """
    Detect 4 rows by analyzing signal activity in horizontal strips
    More robust method that works directly on original images
    """
    height, width = image.shape[:2]
    
    # Divide image into horizontal strips and check signal activity
    strip_height = max(20, height // 100)  # Adaptive strip height
    signal_rows = []
    
    # Scan from top to bottom
    for y in range(height // 10, int(height * 0.7), strip_height):
        strip = image[y:min(y + strip_height, height), :]
        if strip.size == 0:
            continue
        
        # Check if this strip has significant signal activity
        has_signal = detect_signal_activity(strip, threshold=0.02)
        
        if has_signal:
            signal_rows.append(y + strip_height // 2)  # Center of strip
    
    if len(signal_rows) < 4:
        # Not enough signal detected, use even division
        header_start = height // 10
        rhythm_start = int(height * 0.65)
        return np.linspace(header_start, rhythm_start, 5).tolist()
    
    # Find gaps between signal regions (these are row boundaries)
    signal_rows = np.array(sorted(signal_rows))
    
    # Calculate gaps between consecutive signal rows
    gaps = np.diff(signal_rows)
    
    # Large gaps indicate boundaries between rows
    median_gap = np.median(gaps)
    large_gap_threshold = median_gap * 1.5
    
    # Find large gaps
    large_gaps = np.where(gaps > large_gap_threshold)[0]
    
    # Build boundaries
    header_start = height // 10
    rhythm_start = int(height * 0.65)
    
    boundaries = [float(header_start)]
    
    # Add boundaries after large gaps
    for gap_idx in large_gaps:
        boundary = float(signal_rows[gap_idx] + gaps[gap_idx] / 2)
        boundaries.append(boundary)
    
    # Ensure we have 4 rows (5 boundaries)
    if len(boundaries) < 5:
        # Fill in missing boundaries evenly
        current_start = boundaries[0]
        current_end = rhythm_start
        num_missing = 5 - len(boundaries)
        
        if num_missing > 0:
            # Insert evenly spaced boundaries
            spacing = (current_end - current_start) / (num_missing + 1)
            for i in range(1, num_missing + 1):
                boundaries.append(float(current_start + i * spacing))
        
        boundaries.append(float(rhythm_start))
        boundaries = sorted(boundaries)
    
    # Take first 5 boundaries
    if len(boundaries) > 5:
        # Select evenly spaced boundaries
        indices = np.linspace(0, len(boundaries) - 1, 5, dtype=int)
        boundaries = [boundaries[i] for i in indices]
    
    if debug:
        print(f"  Detected 4 rows using signal activity")
        print(f"  Boundaries: {[f'{b:.1f}' for b in boundaries]}")
        spacings = np.diff(boundaries)
        print(f"  Row spacings: {[f'{s:.1f}' for s in spacings]}")
    
    return boundaries


def detect_four_rows_adaptive(image: np.ndarray,
                              debug: bool = False) -> List[float]:
    """
    Adaptive method: tries multiple approaches and picks best
    """
    height, width = image.shape[:2]
    
    methods = []
    
    # Method 1: Projection
    try:
        boundaries_proj = detect_four_rows_from_projection_original(image, debug=False)
        if len(boundaries_proj) == 5:
            spacings = np.diff(boundaries_proj)
            cv = np.std(spacings) / (np.mean(spacings) + 1e-6)
            methods.append(('projection', boundaries_proj, cv))
    except:
        pass
    
    # Method 2: Signal activity
    try:
        boundaries_activity = detect_four_rows_from_signal_activity(image, debug=False)
        if len(boundaries_activity) == 5:
            spacings = np.diff(boundaries_activity)
            cv = np.std(spacings) / (np.mean(spacings) + 1e-6)
            methods.append(('activity', boundaries_activity, cv))
    except:
        pass
    
    # Choose method with most uniform spacing (lowest CV)
    if len(methods) > 0:
        best_method = min(methods, key=lambda x: x[2])
        if debug:
            print(f"  Selected method: {best_method[0]} (CV={best_method[2]:.3f})")
        return best_method[1]
    
    # Fallback: even division
    header_start = height // 10
    rhythm_start = int(height * 0.65)
    return np.linspace(header_start, rhythm_start, 5).tolist()


def extract_four_rows_from_original(image: np.ndarray,
                                    method: str = 'adaptive',
                                    debug: bool = False) -> List[Dict]:
    """
    Extract 4 full-width rows directly from original image
    No preprocessing/resizing - works directly on original coordinates
    
    Args:
        image: Original ECG image (no preprocessing)
        method: Detection method ('adaptive', 'projection', 'activity')
        debug: Print debug info
    
    Returns:
        List of 4 row dictionaries with original image coordinates
    """
    height, width = image.shape[:2]
    
    if debug:
        print("="*60)
        print("EXTRACTING 4 ROWS FROM ORIGINAL IMAGE")
        print("="*60)
        print(f"  Image dimensions: {width}×{height}")
    
    # Detect boundaries directly on original image
    if method == 'projection':
        row_boundaries = detect_four_rows_from_projection_original(image, debug=debug)
    elif method == 'activity':
        row_boundaries = detect_four_rows_from_signal_activity(image, debug=debug)
    else:  # adaptive
        row_boundaries = detect_four_rows_adaptive(image, debug=debug)
    
    # Ensure we have exactly 5 boundaries
    if len(row_boundaries) != 5:
        if debug:
            print(f"  Warning: Expected 5 boundaries, got {len(row_boundaries)}")
        if len(row_boundaries) < 5:
            header_start = height // 10
            rhythm_start = int(height * 0.65)
            row_boundaries = np.linspace(header_start, rhythm_start, 5).tolist()
        else:
            row_boundaries = row_boundaries[:5]
    
    # Extract each row
    rows = []
    
    for row_idx in range(4):
        y_start = int(row_boundaries[row_idx])
        y_end = int(row_boundaries[row_idx + 1])
        
        # Ensure boundaries are valid
        y_start = max(0, min(y_start, height - 1))
        y_end = max(y_start + 1, min(y_end, height))
        
        # Extract full-width row
        row_image = image[y_start:y_end, :]
        
        if row_image.size == 0:
            if debug:
                print(f"  Warning: Row {row_idx} is empty")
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
            print(f"  Row {row_idx}: y=[{y_start}, {y_end}], height={y_end-y_start:.1f}px, width={width}px")
    
    if debug:
        print(f"\nExtracted {len(rows)} rows from original image")
        if len(rows) == 4:
            avg_height = np.mean([r['height'] for r in rows])
            print(f"  Average row height: {avg_height:.1f}px")
    
    return rows


def split_row_into_three_columns(row_image: np.ndarray,
                                 x_start: int = 0,
                                 debug: bool = False) -> List[Tuple[int, int]]:
    """
    Split a single row into 3 equal horizontal parts
    """
    width = row_image.shape[1]
    col_width = width / 3.0
    
    columns = [
        (x_start + int(0 * col_width), x_start + int(1 * col_width)),
        (x_start + int(1 * col_width), x_start + int(2 * col_width)),
        (x_start + int(2 * col_width), x_start + width)
    ]
    
    return columns


def visualize_rows_with_columns(original_image: np.ndarray,
                               rows: List[Dict],
                               save_path: str,
                               max_size_mb: float = 4.0):
    """
    Visualize rows and columns on original image
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    fig, ax = plt.subplots(1, 1, figsize=(20, 12))
    
    # Show original image
    if len(original_image.shape) == 3:
        ax.imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(original_image, cmap='gray')
    
    # Draw boundaries
    row_colors = ['red', 'blue', 'green', 'orange']
    col_colors = ['cyan', 'yellow', 'magenta']
    
    for i, row in enumerate(rows):
        row_color = row_colors[i] if i < len(row_colors) else 'yellow'
        
        y_start = row['y_start']
        y_end = row['y_end']
        x_start = row['x_start']
        x_end = row['x_end']
        
        # Draw row boundary
        ax.axhline(y=y_start, color=row_color, linewidth=3, linestyle='-', alpha=0.8)
        if i == len(rows) - 1:
            ax.axhline(y=y_end, color=row_color, linewidth=3, linestyle='-', alpha=0.8)
        
        # Draw columns
        row_image = row['image']
        columns = split_row_into_three_columns(row_image, x_start=0, debug=False)
        
        for col_idx, (col_x_start, col_x_end) in enumerate(columns):
            col_color = col_colors[col_idx] if col_idx < len(col_colors) else 'white'
            ax.axvline(x=col_x_start, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
            if col_idx == 2:
                ax.axvline(x=col_x_end, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
        
        # Label
        ax.text(x_start + 50, y_start + 50, f"Row {row['row']}",
               color=row_color, fontsize=16, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.set_title(f"4 Rows × 3 Columns (Detected on Original Image)", fontsize=18)
    ax.axis('off')
    
    plt.tight_layout()
    
    # Save
    dpi = 100
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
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
            ax.axhline(y=y_start, color=row_color, linewidth=3, alpha=0.8)
            if i == len(rows) - 1:
                ax.axhline(y=y_end, color=row_color, linewidth=3, alpha=0.8)
            
            row_image = row['image']
            columns = split_row_into_three_columns(row_image, x_start=0, debug=False)
            for col_idx, (col_x_start, col_x_end) in enumerate(columns):
                col_color = col_colors[col_idx] if col_idx < len(col_colors) else 'white'
                ax.axvline(x=col_x_start, color=col_color, linewidth=2, linestyle=':', alpha=0.7)
        
        ax.set_title(f"4 Rows × 3 Columns", fontsize=18)
        ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        file_size_mb = os.path.getsize(save_path) / (1024**2)
    
    return file_size_mb
