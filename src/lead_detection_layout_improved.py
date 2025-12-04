"""
Improved layout-based lead detection using grid lines dynamically
No hardcoded pixel heights - adapts to distorted images
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
from scipy import ndimage
from lead_detection_layout import detect_signal_activity, LAYOUT_MAPPINGS


def cluster_grid_lines(lines: np.ndarray, spacing_threshold: float = None) -> List[float]:
    """
    Cluster grid lines to identify major row/column boundaries
    Groups closely-spaced lines together and returns representative boundaries
    
    Args:
        lines: Array of grid line positions (sorted)
        spacing_threshold: Minimum spacing to consider separate (if None, auto-detect)
    
    Returns:
        List of representative boundary positions
    """
    if len(lines) < 2:
        return lines.tolist()
    
    # Calculate spacings between consecutive lines
    spacings = np.diff(lines)
    
    # Auto-detect threshold: use median spacing as reference
    # Major boundaries have larger gaps than minor grid lines
    if spacing_threshold is None:
        median_spacing = np.median(spacings)
        # Major boundaries are typically 3-5x the minor grid spacing
        spacing_threshold = median_spacing * 2.5
    
    # Find large gaps (major boundaries)
    large_gaps = np.where(spacings > spacing_threshold)[0]
    
    # Start with first line
    boundaries = [float(lines[0])]
    
    # Add lines after large gaps (these are major boundaries)
    for gap_idx in large_gaps:
        boundaries.append(float(lines[gap_idx + 1]))
    
    # Always include last line
    if boundaries[-1] != lines[-1]:
        boundaries.append(float(lines[-1]))
    
    return boundaries


def detect_row_boundaries_from_grid(h_lines: np.ndarray, image_height: int,
                                    debug: bool = False) -> Tuple[float, float, List[float]]:
    """
    Detect row boundaries using grid lines dynamically
    Finds header boundary, main region boundaries, and rhythm strip boundary
    
    Args:
        h_lines: Horizontal grid lines (sorted)
        image_height: Image height in pixels
        debug: Print debug info
    
    Returns:
        (header_boundary, rhythm_boundary, row_boundaries)
    """
    if len(h_lines) < 5:
        # Fallback: use percentage-based if not enough lines
        return image_height * 0.15, image_height * 0.65, []
    
    # Find header boundary: look for first significant signal activity
    header_boundary = None
    for i, h_line in enumerate(h_lines):
        if h_line < image_height * 0.05:  # Skip very top
            continue
        if h_line > image_height * 0.3:  # Don't search too far
            break
        
        # Check spacing: header usually has larger gap before first signal
        if i > 0:
            gap = h_line - h_lines[i-1]
            avg_spacing = np.median(np.diff(h_lines[i:min(i+10, len(h_lines))]))
            
            # Large gap indicates header boundary
            if gap > avg_spacing * 2.0:
                header_boundary = h_line
                break
    
    if header_boundary is None:
        # Use first line after top 10% as header boundary
        header_boundary = h_lines[h_lines > image_height * 0.10]
        header_boundary = float(header_boundary[0]) if len(header_boundary) > 0 else image_height * 0.15
    
    # Filter lines below header
    main_lines = h_lines[h_lines > header_boundary]
    
    if len(main_lines) < 3:
        return header_boundary, image_height * 0.65, []
    
    # Find rhythm strip boundary: look for large gap indicating rhythm strip start
    # Rhythm strip typically starts around 60-70% of image height
    rhythm_boundary = None
    rhythm_search_start = int(len(main_lines) * 0.6)
    
    for i in range(rhythm_search_start, len(main_lines) - 1):
        gap = main_lines[i+1] - main_lines[i]
        avg_spacing = np.median(np.diff(main_lines[max(0, i-5):i+1]))
        
        # Large gap indicates rhythm strip boundary
        if gap > avg_spacing * 2.5:
            rhythm_boundary = main_lines[i]
            break
    
    if rhythm_boundary is None:
        # Use percentage-based fallback
        rhythm_boundary = image_height * 0.65
    
    # Get main region lines (between header and rhythm)
    main_region_lines = main_lines[main_lines < rhythm_boundary]
    
    if len(main_region_lines) < 3:
        return header_boundary, rhythm_boundary, []
    
    # Cluster main region lines to find row boundaries
    # ECG typically has 3-4 rows, each with multiple grid lines
    row_boundaries = cluster_grid_lines(main_region_lines, spacing_threshold=None)
    
    # Ensure we have reasonable number of rows (3-4)
    if len(row_boundaries) < 3:
        # Not enough boundaries detected, divide evenly
        num_rows = 3
        row_boundaries = np.linspace(main_region_lines[0], 
                                     main_region_lines[-1], 
                                     num_rows + 1).tolist()
    elif len(row_boundaries) > 5:
        # Too many boundaries, keep only major ones
        # Take first, middle, and last
        row_boundaries = [row_boundaries[0], 
                          row_boundaries[len(row_boundaries)//2],
                          row_boundaries[-1]]
    
    if debug:
        print(f"  Header boundary: {header_boundary:.1f}")
        print(f"  Rhythm boundary: {rhythm_boundary:.1f}")
        print(f"  Row boundaries: {[f'{b:.1f}' for b in row_boundaries]}")
    
    return header_boundary, rhythm_boundary, row_boundaries


def detect_column_boundaries_from_grid(v_lines: np.ndarray, image_width: int,
                                      layout_type: str = '3x4',
                                      debug: bool = False) -> List[float]:
    """
    Detect column boundaries using grid lines dynamically
    
    Args:
        v_lines: Vertical grid lines (sorted)
        image_width: Image width in pixels
        layout_type: Expected layout ('3x4', '4x3', etc.)
        debug: Print debug info
    
    Returns:
        List of column boundary positions
    """
    if len(v_lines) < 3:
        # Fallback: divide evenly based on layout
        num_cols = 4 if '4' in layout_type else 3
        return np.linspace(0, image_width, num_cols + 1).tolist()
    
    # Determine expected number of columns from layout
    if layout_type == '3x4' or layout_type == '4x4':
        expected_cols = 4
    elif layout_type == '4x3':
        expected_cols = 3
    elif layout_type == '6x2':
        expected_cols = 2
    else:
        expected_cols = 4  # Default
    
    # Cluster vertical lines to find column boundaries
    column_boundaries = cluster_grid_lines(v_lines, spacing_threshold=None)
    
    # Adjust to match expected number of columns
    if len(column_boundaries) < expected_cols:
        # Not enough boundaries, divide evenly
        column_boundaries = np.linspace(v_lines[0], v_lines[-1], 
                                       expected_cols + 1).tolist()
    elif len(column_boundaries) > expected_cols + 1:
        # Too many boundaries, select evenly spaced ones
        indices = np.linspace(0, len(column_boundaries)-1, expected_cols + 1, dtype=int)
        column_boundaries = [column_boundaries[i] for i in indices]
    
    if debug:
        print(f"  Column boundaries: {[f'{b:.1f}' for b in column_boundaries]}")
    
    return column_boundaries


def detect_ecg_layout_improved(image: np.ndarray, grid_result: dict,
                              debug: bool = False) -> Tuple[str, List[Tuple], List[float], List[float]]:
    """
    Improved ECG layout detection using grid lines dynamically
    No hardcoded pixel heights - adapts to image distortion
    
    Args:
        image: ECG image
        grid_result: Grid detection results
        debug: Print debug info
    
    Returns:
        (layout_type, active_positions, h_divisions, v_divisions)
    """
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    v_lines = np.array(sorted(grid_result.get('v_lines', [])))
    
    if len(h_lines) < 2 or len(v_lines) < 2:
        if debug:
            print("Not enough grid lines detected")
        return None, [], [], []
    
    height, width = image.shape[:2]
    
    # Detect boundaries dynamically from grid lines
    header_boundary, rhythm_boundary, row_boundaries = detect_row_boundaries_from_grid(
        h_lines, height, debug=debug
    )
    
    if len(row_boundaries) == 0:
        if debug:
            print("Failed to detect row boundaries")
        return None, [], [], []
    
    # Detect signal activity to determine layout
    # Try different layout types and see which matches
    layout_candidates = ['3x4', '4x3', '4x4']
    best_layout = None
    best_match_score = 0
    best_divisions = None
    
    for layout_type in layout_candidates:
        # Get column boundaries for this layout
        v_divisions = detect_column_boundaries_from_grid(
            v_lines, width, layout_type, debug=False
        )
        
        if len(v_divisions) < 2:
            continue
        
        # Check signal activity in each cell
        signal_grid = []
        for i in range(len(row_boundaries) - 1):
            row_signals = []
            for j in range(len(v_divisions) - 1):
                y_start = int(row_boundaries[i])
                y_end = int(row_boundaries[i + 1])
                x_start = int(v_divisions[j])
                x_end = int(v_divisions[j + 1])
                
                region = image[y_start:y_end, x_start:x_end]
                has_signal = detect_signal_activity(region, threshold=0.02)
                row_signals.append(has_signal)
            
            signal_grid.append(row_signals)
        
        # Count matches with expected layout
        lead_mapping = LAYOUT_MAPPINGS.get(layout_type)
        if lead_mapping is None:
            continue
        
        match_score = 0
        active_positions = []
        
        for i, row in enumerate(signal_grid):
            for j, has_signal in enumerate(row):
                if has_signal:
                    active_positions.append((i, j))
                    # Check if this position matches expected layout
                    if i < len(lead_mapping) and j < len(lead_mapping[i]):
                        if lead_mapping[i][j] is not None:
                            match_score += 1
        
        # Prefer layouts with more matches and reasonable number of active cells
        if match_score > best_match_score and len(active_positions) >= 9:
            best_match_score = match_score
            best_layout = layout_type
            best_divisions = (row_boundaries, v_divisions)
    
    if best_layout is None:
        # Fallback: use first candidate
        best_layout = '3x4'
        v_divisions = detect_column_boundaries_from_grid(v_lines, width, best_layout, debug=False)
        best_divisions = (row_boundaries, v_divisions)
        
        # Re-detect active positions
        active_positions = []
        for i in range(len(row_boundaries) - 1):
            for j in range(len(v_divisions) - 1):
                y_start = int(row_boundaries[i])
                y_end = int(row_boundaries[i + 1])
                x_start = int(v_divisions[j])
                x_end = int(v_divisions[j + 1])
                
                region = image[y_start:y_end, x_start:x_end]
                if detect_signal_activity(region, threshold=0.02):
                    active_positions.append((i, j))
    
    h_divisions, v_divisions = best_divisions
    
    if debug:
        print(f"\nDetected layout: {best_layout}")
        print(f"Active cells: {len(active_positions)}")
        print(f"Match score: {best_match_score}")
    
    return best_layout, active_positions, h_divisions, v_divisions


def detect_lead_regions_layout_improved(image: np.ndarray, grid_result: dict,
                                       debug: bool = False) -> List[Dict]:
    """
    Improved lead region detection using grid lines dynamically
    No hardcoded pixel heights - adapts to distorted images
    
    Args:
        image: ECG image
        grid_result: Grid detection results
        debug: Print debug info
    
    Returns:
        List of lead regions with names and bounds
    """
    # Detect layout using improved method
    layout_type, active_positions, h_divisions, v_divisions = detect_ecg_layout_improved(
        image, grid_result, debug=debug
    )
    
    if layout_type is None or len(active_positions) == 0:
        if debug:
            print("Failed to detect layout")
        return []
    
    # Get lead name mapping for this layout
    lead_mapping = LAYOUT_MAPPINGS.get(layout_type)
    if lead_mapping is None:
        if debug:
            print(f"No mapping for layout {layout_type}")
        return []
    
    # Create regions for detected leads
    regions = []
    height, width = image.shape[:2]
    
    for row, col in active_positions:
        # Get lead name from mapping
        if row < len(lead_mapping) and col < len(lead_mapping[row]):
            lead_name = lead_mapping[row][col]
        else:
            continue
        
        # Skip empty cells (None in mapping)
        if lead_name is None:
            continue
        
        # Get bounds from divisions (these are dynamically determined from grid lines)
        if row >= len(h_divisions) - 1 or col >= len(v_divisions) - 1:
            continue
        
        y_start = int(h_divisions[row])
        y_end = int(h_divisions[row + 1])
        x_start = int(v_divisions[col])
        x_end = int(v_divisions[col + 1])
        
        region = {
            'lead_name': lead_name,
            'x_start': x_start,
            'x_end': x_end,
            'y_start': y_start,
            'y_end': y_end,
            'is_rhythm_strip': False
        }
        
        regions.append(region)
        
        if debug:
            print(f"{lead_name:12s}: region ({x_start}, {y_start}) to ({x_end}, {y_end})")
    
    # Detect rhythm strip dynamically using grid lines
    h_lines = np.array(sorted(grid_result.get('h_lines', [])))
    
    # Find rhythm strip boundary from grid lines
    _, rhythm_boundary, _ = detect_row_boundaries_from_grid(h_lines, height, debug=False)
    
    h_lines_bottom = h_lines[h_lines > rhythm_boundary]
    
    if len(h_lines_bottom) > 2:
        # Rhythm strip exists - use first grid line after rhythm boundary
        y_start = int(h_lines_bottom[0])
        y_end = height
        x_start = 0
        x_end = width
        
        region_rhythm = image[y_start:y_end, x_start:x_end]
        if detect_signal_activity(region_rhythm, threshold=0.02):
            regions.append({
                'lead_name': 'II (rhythm)',
                'x_start': x_start,
                'x_end': x_end,
                'y_start': y_start,
                'y_end': y_end,
                'is_rhythm_strip': True
            })
            
            if debug:
                print(f"{'II (rhythm)':12s}: region ({x_start}, {y_start}) to ({x_end}, {y_end})")
    
    if debug:
        print(f"\nTotal regions detected: {len(regions)}")
    
    return regions

