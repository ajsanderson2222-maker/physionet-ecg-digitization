"""
Convert separated traces into lead regions (4 rows × 3 columns = 12 leads)
Integrates improved trace separation with column splitting
"""

import numpy as np
from typing import List, Dict, Optional
from trace_separator_improved import separate_traces_improved


# Standard ECG lead mapping (4 rows × 3 columns)
LEAD_MAPPING = [
    ['I', 'II', 'III'],        # Row 0
    ['aVR', 'aVL', 'aVF'],     # Row 1
    ['V1', 'V2', 'V3'],        # Row 2
    ['V4', 'V5', 'V6']         # Row 3
]


def split_trace_into_columns(trace_image: np.ndarray,
                             x_start: int = 0) -> List[tuple]:
    """
    Split a single trace into 3 equal columns
    
    Args:
        trace_image: Image of a single trace (full width)
        x_start: Starting x-coordinate (for absolute coordinates)
    
    Returns:
        List of (x_start, x_end) tuples for each column
    """
    width = trace_image.shape[1]
    
    # Divide into 3 equal parts
    col_width = width / 3.0
    
    columns = [
        (x_start + int(0 * col_width), x_start + int(1 * col_width)),
        (x_start + int(1 * col_width), x_start + int(2 * col_width)),
        (x_start + int(2 * col_width), x_start + width)
    ]
    
    return columns


def traces_to_lead_regions(preprocessed_image: np.ndarray,
                          original_image: np.ndarray,
                          grid_result: Optional[dict] = None,
                          debug: bool = False) -> List[Dict]:
    """
    Convert separated traces into lead regions using improved trace separation
    
    This function:
    1. Separates image into 4 traces (rows) using improved method
    2. Splits each trace into 3 columns
    3. Maps to standard ECG lead names
    
    Args:
        preprocessed_image: Preprocessed image (for detection)
        original_image: Original image (for extraction)
        grid_result: Optional grid detection results
        debug: Print debug info
    
    Returns:
        List of lead region dictionaries:
        {
            'lead_name': str (e.g., 'I', 'II', 'V1', etc.),
            'row': int (0-3),
            'col': int (0-2),
            'y_start': int,
            'y_end': int,
            'x_start': int,
            'x_end': int,
            'image': np.ndarray  # Extracted lead image
        }
    """
    if debug:
        print("="*60)
        print("CONVERTING TRACES TO LEAD REGIONS")
        print("="*60)
    
    # Step 1: Separate into 4 traces
    traces, extracted_image = separate_traces_improved(
        preprocessed_image,
        original_image,
        grid_result=grid_result,
        expected_num_rows=4,
        debug=debug
    )
    
    if len(traces) != 4:
        if debug:
            print(f"  Warning: Expected 4 traces, got {len(traces)}")
        return []
    
    # Step 2: Split each trace into 3 columns and create lead regions
    lead_regions = []
    
    for trace in traces:
        row_idx = trace['row']
        trace_image = trace['image']
        # Full-width trace image
        y_start = trace['y_start']
        y_end = trace['y_end']
        
        # Split trace into 3 columns
        columns = split_trace_into_columns(trace_image, x_start=0)
        
        for col_idx, (col_x_start, col_x_end) in enumerate(columns):
            # Map to lead name
            if row_idx < len(LEAD_MAPPING) and col_idx < len(LEAD_MAPPING[row_idx]):
                lead_name = LEAD_MAPPING[row_idx][col_idx]
            else:
                lead_name = f"R{row_idx}C{col_idx}"
            
            # Extract column image
            col_image = trace_image[:, col_x_start:col_x_end]
            
            # Create lead region dictionary
            lead_region = {
                'lead_name': lead_name,
                'row': row_idx,
                'col': col_idx,
                'y_start': y_start,
                'y_end': y_end,
                'x_start': col_x_start,
                'x_end': col_x_end,
                'image': col_image.copy(),
                'height': y_end - y_start,
                'width': col_x_end - col_x_start
            }
            
            lead_regions.append(lead_region)
            
            if debug:
                print(f"  {lead_name:4s} (R{row_idx}C{col_idx}): "
                      f"({col_x_start}, {y_start}) to ({col_x_end}, {y_end}), "
                      f"size {col_x_end-col_x_start}×{y_end-y_start}px")
    
    if debug:
        print(f"\n  Created {len(lead_regions)} lead regions")
    
    return lead_regions


def extract_leads_using_improved_separation(preprocessed_image: np.ndarray,
                                           original_image: np.ndarray,
                                           grid_result: Optional[dict] = None,
                                           debug: bool = False) -> Dict:
    """
    Extract all leads using improved trace separation method
    
    This is a complete pipeline that:
    1. Separates traces using improved method
    2. Splits into lead regions
    3. Returns results in format compatible with existing extraction pipeline
    
    Args:
        preprocessed_image: Preprocessed image (for detection)
        original_image: Original image (for extraction)
        grid_result: Optional grid detection results
        debug: Print debug info
    
    Returns:
        Dictionary mapping lead names to region dictionaries
    """
    lead_regions = traces_to_lead_regions(
        preprocessed_image,
        original_image,
        grid_result=grid_result,
        debug=debug
    )
    
    # Convert to dictionary format
    leads_dict = {}
    for region in lead_regions:
        lead_name = region['lead_name']
        leads_dict[lead_name] = region
    
    return leads_dict
