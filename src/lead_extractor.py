"""
Clean ECG lead extraction from detected rows
Extracts the 12 standard ECG leads from row-detected images
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple


# Standard ECG lead layout (row → leads mapping)
LEAD_LAYOUT = {
    0: ['I', 'aVR', 'V1', 'V4'],      # Row 0
    1: ['II', 'aVL', 'V2', 'V5'],     # Row 1
    2: ['III', 'aVF', 'V3', 'V6'],    # Row 2
    3: ['II']                          # Row 3 (rhythm strip)
}


def split_row_into_leads(row_data: Dict, image: np.ndarray, px_per_mm: float = 8.0) -> List[Dict]:
    """
    Split a row into individual lead regions using proper margins

    ECG layout (per user specifications):
    - Left margin: 10mm (80px at 8 px/mm)
    - Calibration pulse offset: 5mm (40px) - shift all leads right to account for cal pulse
    - 4 lead sections: 480px each
    - Middle margin: 10mm (80px)
    - Right margin: 15mm (120px)
    - Total: 80 + 40 (shift) + 4×480 + 80 + 120 = 2240px

    Args:
        row_data: Row dictionary with y_start, y_end, x_start, x_end, lead_names
        image: Full ECG image
        px_per_mm: Pixels per millimeter (default 8.0)

    Returns:
        List of lead dictionaries with bounds and image regions
    """
    y_start = row_data['y_start']
    y_end = row_data['y_end']
    x_start = row_data['x_start']
    x_end = row_data['x_end']

    lead_names = row_data['lead_names']
    num_leads = len(lead_names)

    # Extract row image
    row_image = image[y_start:y_end, x_start:x_end]
    row_width = x_end - x_start

    # Calculate margins
    left_margin_px = int(10 * px_per_mm)  # 10mm = 80px
    cal_pulse_shift_px = int(5 * px_per_mm)  # Additional 5mm shift for calibration pulse = 40px
    middle_margin_px = int(10 * px_per_mm)  # 10mm = 80px
    right_margin_px = int(15 * px_per_mm)  # 15mm = 120px

    # Calculate usable width for leads
    total_margins = left_margin_px + middle_margin_px + right_margin_px
    usable_width = row_width - total_margins  # Should be 1920px

    # Width per lead
    lead_width = usable_width / num_leads  # Should be 480px per lead

    leads = []
    for i, lead_name in enumerate(lead_names):
        # Calculate lead boundaries
        # Start after left margin + calibration pulse shift, then add i×lead_width
        lead_x_start_rel = left_margin_px + cal_pulse_shift_px + int(i * lead_width)
        lead_x_end_rel = left_margin_px + cal_pulse_shift_px + int((i + 1) * lead_width)

        # Extract lead image region
        lead_image = row_image[:, lead_x_start_rel:lead_x_end_rel]

        leads.append({
            'lead_name': lead_name,
            'row_index': row_data['row_index'],
            'lead_index': i,
            'y_start': y_start,
            'y_end': y_end,
            'x_start': x_start + lead_x_start_rel,
            'x_end': x_start + lead_x_end_rel,
            'image': lead_image
        })

    return leads


def extract_all_leads(image: np.ndarray, rows: List[Dict]) -> Dict[str, Dict]:
    """
    Extract all 12 leads from detected rows

    Args:
        image: Full ECG image
        rows: List of detected row dictionaries

    Returns:
        Dictionary mapping lead names to lead data
    """
    all_leads = {}

    for row in rows:
        # Skip rhythm strip for now (we'll handle it separately)
        if row['is_rhythm_strip']:
            continue

        leads = split_row_into_leads(row, image)

        for lead in leads:
            all_leads[lead['lead_name']] = lead

    return all_leads
