"""
Lead label detection using OCR
Identifies lead regions (I, II, III, aVR, aVL, aVF, V1-V6) from text labels
"""

import numpy as np
import cv2
import easyocr
from typing import List, Dict, Tuple, Optional
import re


# Standard 12-lead ECG names
STANDARD_LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


def normalize_lead_name(text: str) -> Optional[str]:
    """
    Normalize OCR text to standard lead name

    Args:
        text: Raw OCR text

    Returns:
        Normalized lead name or None if not a valid lead
    """
    # Remove spaces and periods
    text = text.strip().replace(' ', '').replace('.', '')

    # Handle common OCR mistakes
    text = text.replace('0', 'O').replace('8', 'B')

    # Check for augmented leads (case-sensitive)
    if text in ['aVR', 'avR', 'AVR', 'aVr']:
        return 'aVR'
    if text in ['aVL', 'avL', 'AVL', 'aVl']:
        return 'aVL'
    if text in ['aVF', 'avF', 'AVF', 'aVf']:
        return 'aVF'

    # Check for Roman numerals (I, II, III)
    text_upper = text.upper()
    if text_upper in ['I', 'II', 'III']:
        return text_upper

    # Check for V leads with digit (V1-V6)
    match = re.search(r'[Vv]([1-6])', text)
    if match:
        return f'V{match.group(1)}'

    return None


def detect_lead_labels_ocr(image: np.ndarray, debug: bool = False) -> List[Dict]:
    """
    Detect lead labels using OCR

    Args:
        image: Input ECG image
        debug: Print debug info

    Returns:
        List of detected leads with positions and bounding boxes
    """
    # Initialize EasyOCR reader (English)
    if debug:
        print("Initializing OCR reader...")

    reader = easyocr.Reader(['en'], gpu=False, verbose=False)

    # Skip the top header region (usually patient info, not lead labels)
    # Lead labels are typically in the middle/bottom regions
    height, width = image.shape[:2]
    header_height = int(height * 0.15)  # Skip top 15%

    # Lead labels are typically on the left 20% of the image
    label_width = int(width * 0.15)  # Search left 15% only

    search_region = image[header_height:, :label_width, :]

    # Preprocess: convert to grayscale to remove red grid color
    # This makes the black text stand out better
    if len(search_region.shape) == 3:
        search_region = cv2.cvtColor(search_region, cv2.COLOR_BGR2GRAY)

    # EasyOCR works well with grayscale - no need for threshold

    # Use allowlist to only detect characters used in ECG lead names
    # Valid characters: I, V, a, R, L, F, 1-6
    allowlist = 'IVaRLF123456'

    # Run OCR on image with allowlist
    if debug:
        print("Running OCR on image with allowlist (left edge only)...")

    results = reader.readtext(search_region, allowlist=allowlist,
                             paragraph=False,  # Don't group text
                             min_size=5,  # Lower threshold for small text
                             text_threshold=0.5)  # Lower confidence threshold

    # Process results
    detected_leads = []

    for bbox, text, confidence in results:
        # Normalize lead name
        lead_name = normalize_lead_name(text)

        if lead_name is not None:
            # Get bounding box coordinates (relative to search_region)
            top_left = bbox[0]
            bottom_right = bbox[2]

            # Adjust coordinates back to original image
            # (search_region was cropped: [header_height:, :label_width, :])
            x_min = int(min(top_left[0], bottom_right[0]))
            y_min = int(min(top_left[1], bottom_right[1])) + header_height
            x_max = int(max(top_left[0], bottom_right[0]))
            y_max = int(max(top_left[1], bottom_right[1])) + header_height

            # Calculate label center
            label_x = (x_min + x_max) // 2
            label_y = (y_min + y_max) // 2

            detected_leads.append({
                'lead_name': lead_name,
                'label_position': (label_x, label_y),
                'label_bbox': (x_min, y_min, x_max, y_max),
                'confidence': confidence,
                'raw_text': text
            })

            if debug:
                print(f"  Found: {lead_name} at ({label_x}, {label_y}), "
                      f"confidence={confidence:.2f}, text='{text}'")

    if debug:
        print(f"\nDetected {len(detected_leads)}/{len(STANDARD_LEADS)} leads")

    return detected_leads


def define_extraction_regions(detected_leads: List[Dict], image_shape: Tuple,
                              grid_result: dict, debug: bool = False) -> List[Dict]:
    """
    Define extraction regions based on detected lead labels

    Strategy:
    - Lead labels are typically at the top-left of each lead's signal region
    - Use label positions + grid lines to define boundaries
    - Region extends from label position to next horizontal/vertical divider

    Args:
        detected_leads: List of detected leads from OCR
        image_shape: Shape of the image (height, width)
        grid_result: Grid detection results with h_lines and v_lines
        debug: Print debug info

    Returns:
        List of extraction regions with bounds
    """
    height, width = image_shape[:2]
    h_lines = np.array(grid_result.get('h_lines', []))
    v_lines = np.array(grid_result.get('v_lines', []))

    if len(detected_leads) == 0:
        if debug:
            print("No leads detected - cannot define regions")
        return []

    # Sort leads by position (top to bottom, left to right)
    detected_leads = sorted(detected_leads,
                          key=lambda x: (x['label_position'][1], x['label_position'][0]))

    regions = []

    for lead_info in detected_leads:
        lead_name = lead_info['lead_name']
        label_x, label_y = lead_info['label_position']

        # Define region boundaries
        # Start: just after the label
        x_start = label_x
        y_start = label_y

        # Find next vertical grid line (right boundary)
        v_lines_right = v_lines[v_lines > label_x]
        if len(v_lines_right) > 0:
            # Take several grid lines to the right (typical lead width)
            lead_width_boxes = 20  # ~2.5 seconds at 25mm/s
            v_idx = min(lead_width_boxes, len(v_lines_right) - 1)
            x_end = int(v_lines_right[v_idx]) if v_idx < len(v_lines_right) else width
        else:
            x_end = width

        # Find next horizontal grid line (bottom boundary)
        h_lines_below = h_lines[h_lines > label_y]
        if len(h_lines_below) > 0:
            # Take several grid lines below (typical lead height)
            lead_height_boxes = 8  # ~0.8 mV range
            h_idx = min(lead_height_boxes, len(h_lines_below) - 1)
            y_end = int(h_lines_below[h_idx]) if h_idx < len(h_lines_below) else height
        else:
            y_end = height

        # Special handling for rhythm strip (usually at bottom, full width)
        if lead_name == 'II' and label_y > height * 0.6:
            lead_name = 'II (rhythm)'
            x_start = 0
            x_end = width
            y_end = height

        region = {
            'lead_name': lead_name,
            'x_start': x_start,
            'x_end': x_end,
            'y_start': y_start,
            'y_end': y_end,
            'label_position': (label_x, label_y),
            'is_rhythm_strip': 'rhythm' in lead_name.lower()
        }

        regions.append(region)

        if debug:
            print(f"{lead_name:12s}: region ({x_start}, {y_start}) to ({x_end}, {y_end}), "
                  f"size {x_end-x_start}×{y_end-y_start} px")

    if debug:
        print(f"\nDefined {len(regions)} extraction regions")

    return regions


def detect_lead_regions_with_ocr(image: np.ndarray, grid_result: dict,
                                 debug: bool = False) -> List[Dict]:
    """
    Detect lead regions using OCR to identify labels

    Args:
        image: Input ECG image
        grid_result: Grid detection results
        debug: Print debug info

    Returns:
        List of lead regions with bounds
    """
    # Detect lead labels
    detected_leads = detect_lead_labels_ocr(image, debug=debug)

    if len(detected_leads) == 0:
        if debug:
            print("No leads detected - falling back to grid-based detection")
        return []

    # Define extraction regions
    regions = define_extraction_regions(detected_leads, image.shape,
                                       grid_result, debug=debug)

    return regions


def visualize_lead_detection(image: np.ndarray, detected_leads: List[Dict],
                            regions: List[Dict], save_path: str):
    """
    Visualize detected lead labels and extraction regions

    Args:
        image: Original image
        detected_leads: Detected lead labels from OCR
        regions: Defined extraction regions
        save_path: Path to save visualization
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(1, 1, figsize=(20, 12))

    # Show image
    if len(image.shape) == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap='gray')

    colors = plt.cm.rainbow(np.linspace(0, 1, len(regions)))

    # Draw detected labels
    for lead_info in detected_leads:
        label_x, label_y = lead_info['label_position']
        x_min, y_min, x_max, y_max = lead_info['label_bbox']

        # Draw label bounding box
        rect = Rectangle((x_min, y_min), x_max - x_min, y_max - y_min,
                        fill=False, edgecolor='red', linewidth=2)
        ax.add_patch(rect)

        # Label text
        ax.text(label_x, label_y - 10, lead_info['lead_name'],
               color='red', fontsize=12, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Draw extraction regions
    for region, color in zip(regions, colors):
        x_start = region['x_start']
        x_end = region['x_end']
        y_start = region['y_start']
        y_end = region['y_end']

        rect = Rectangle((x_start, y_start), x_end - x_start, y_end - y_start,
                        fill=False, edgecolor=color, linewidth=2, linestyle='--', alpha=0.7)
        ax.add_patch(rect)

        # Region label
        ax.text(x_start + 5, y_start + 15, region['lead_name'],
               color=color, fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    ax.set_title(f"Lead Detection (OCR) - {len(regions)} regions", fontsize=16)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()

    import os
    file_size_mb = os.path.getsize(save_path) / (1024**2)
    return file_size_mb
