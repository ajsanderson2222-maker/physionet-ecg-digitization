"""
ECG Image Preprocessing Module
- Grid detection and calibration
- Lead region identification and cropping
"""

import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class GridCalibration:
    """ECG grid calibration parameters"""
    time_scale: float = 25.0  # mm/s (standard)
    amplitude_scale: float = 10.0  # mm/mV (standard)
    small_box_mm: float = 1.0  # Small grid box size
    large_box_mm: float = 5.0  # Large grid box size

    def pixels_to_time(self, pixels: int, pixels_per_mm: float, sampling_rate: int) -> int:
        """Convert pixels to time samples"""
        mm = pixels / pixels_per_mm
        seconds = mm / self.time_scale
        samples = int(seconds * sampling_rate)
        return samples

    def pixels_to_mv(self, pixels: int, pixels_per_mm: float) -> float:
        """Convert pixels to millivolts"""
        mm = pixels / pixels_per_mm
        mv = mm / self.amplitude_scale
        return mv


@dataclass
class LeadRegion:
    """Bounding box for a lead region"""
    lead_name: str
    x: int
    y: int
    width: int
    height: int
    row: int  # Which row (0-3)
    col: int  # Which column (0-2)

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Crop this region from the image"""
        return image[self.y:self.y+self.height, self.x:self.x+self.width]


class ECGPreprocessor:
    """Preprocessing pipeline for ECG images"""

    # Standard 12-lead ECG layout (4 rows)
    # First 3 rows: 4 columns each (I-III, aVR-aVF, V1-V6)
    # Row 4 is the long rhythm strip (Lead II)
    LEAD_LAYOUT = [
        ['I', 'aVR', 'V1', 'V4'],
        ['II', 'aVL', 'V2', 'V5'],
        ['III', 'aVF', 'V3', 'V6'],
        ['II_long']  # Full-width rhythm strip
    ]

    def __init__(self, debug: bool = False):
        self.debug = debug
        self.calibration = GridCalibration()

    def load_image(self, image_path: str) -> np.ndarray:
        """Load and preprocess image"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Convert RGBA to RGB if needed
        if img.shape[-1] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        return img

    def detect_grid_lines_hough(self, image: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Robust grid line detection using Hough Transform

        Returns:
            (horizontal_lines, vertical_lines): Lists of y and x coordinates
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Edge detection with Canny
        # Use adaptive thresholds based on image statistics
        median_val = np.median(gray)
        lower_thresh = int(max(0, 0.66 * median_val))
        upper_thresh = int(min(255, 1.33 * median_val))

        edges = cv2.Canny(gray, lower_thresh, upper_thresh, apertureSize=3)

        # Apply Hough Line Transform
        # Tuned for ECG grid lines (1 pixel resolution, 1 degree angular resolution)
        lines = cv2.HoughLines(edges, rho=1, theta=np.pi/180, threshold=100)

        horizontal_positions = []
        vertical_positions = []

        if lines is not None:
            for line in lines:
                rho, theta = line[0]

                # Nearly horizontal lines (theta close to 0 or pi)
                if abs(theta) < np.pi/18 or abs(theta - np.pi) < np.pi/18:  # ~10 degrees
                    # Convert to y-coordinate
                    y = int(abs(rho) / np.sin(theta + 1e-10)) if abs(np.sin(theta)) > 0.1 else int(rho)
                    if 0 <= y < image.shape[0]:
                        horizontal_positions.append(y)

                # Nearly vertical lines (theta close to pi/2)
                elif abs(theta - np.pi/2) < np.pi/18:  # ~10 degrees
                    # Convert to x-coordinate
                    x = int(abs(rho) / np.cos(theta - np.pi/2 + 1e-10)) if abs(np.cos(theta - np.pi/2)) > 0.1 else int(rho)
                    if 0 <= x < image.shape[1]:
                        vertical_positions.append(x)

        # Cluster nearby positions
        horizontal_lines = self._cluster_lines(np.array(sorted(horizontal_positions)), min_distance=5)
        vertical_lines = self._cluster_lines(np.array(sorted(vertical_positions)), min_distance=5)

        if self.debug:
            print(f"Hough detected {len(horizontal_lines)} horizontal lines, {len(vertical_lines)} vertical lines")

        return horizontal_lines, vertical_lines

    def detect_grid_lines(self, image: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Detect horizontal and vertical grid lines using hybrid approach
        Primary: Gradient-based detection (color/brightness agnostic)
        Fallback: Hough or morphological

        Returns:
            (horizontal_lines, vertical_lines): Lists of y and x coordinates
        """
        # Minimum expected lines for a good detection
        MIN_HORIZONTAL = 50
        MIN_VERTICAL = 50

        # Try gradient-based detection first (most robust, color-agnostic)
        h_lines_grad, v_lines_grad = self.detect_grid_lines_gradient(image)

        # If gradient succeeded for both directions, use it
        if len(h_lines_grad) >= MIN_HORIZONTAL and len(v_lines_grad) >= MIN_VERTICAL:
            if self.debug:
                print(f"Using gradient detection: {len(h_lines_grad)} H-lines, {len(v_lines_grad)} V-lines")
            return h_lines_grad, v_lines_grad

        # Otherwise, try Hough Transform
        if self.debug:
            print(f"Gradient insufficient ({len(h_lines_grad)} H, {len(v_lines_grad)} V), trying Hough...")

        h_lines_hough, v_lines_hough = self.detect_grid_lines_hough(image)

        # If Hough succeeded, use it
        if len(h_lines_hough) >= MIN_HORIZONTAL and len(v_lines_hough) >= MIN_VERTICAL:
            if self.debug:
                print(f"Using Hough detection: {len(h_lines_hough)} H-lines, {len(v_lines_hough)} V-lines")
            return h_lines_hough, v_lines_hough

        # Last resort: morphological approach
        if self.debug:
            print(f"Hough insufficient ({len(h_lines_hough)} H, {len(v_lines_hough)} V), trying morphological...")

        h_lines_morph, v_lines_morph = self.detect_grid_lines_morphological(image)

        # Use best available result for each direction
        horizontal_lines = h_lines_grad
        vertical_lines = v_lines_grad

        if len(h_lines_hough) > len(horizontal_lines):
            horizontal_lines = h_lines_hough
        if len(v_lines_hough) > len(vertical_lines):
            vertical_lines = v_lines_hough
        if len(h_lines_morph) > len(horizontal_lines):
            horizontal_lines = h_lines_morph
        if len(v_lines_morph) > len(vertical_lines):
            vertical_lines = v_lines_morph

        if self.debug:
            print(f"Final: {len(horizontal_lines)} horizontal lines, {len(vertical_lines)} vertical lines")

        return horizontal_lines, vertical_lines

    def detect_grid_lines_gradient(self, image: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Grid line detection using gradient/edge analysis
        Color and brightness agnostic - detects high contrast regions

        Returns:
            (horizontal_lines, vertical_lines): Lists of y and x coordinates
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Compute gradients in both directions using Sobel
        # Horizontal gradient (detects vertical edges/lines)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_x = np.abs(grad_x)

        # Vertical gradient (detects horizontal edges/lines)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_y = np.abs(grad_y)

        # Normalize gradients to 0-255
        grad_x = np.uint8(255 * grad_x / grad_x.max()) if grad_x.max() > 0 else np.zeros_like(gray, dtype=np.uint8)
        grad_y = np.uint8(255 * grad_y / grad_y.max()) if grad_y.max() > 0 else np.zeros_like(gray, dtype=np.uint8)

        # Threshold gradients to get strong edges
        _, grad_x_thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, grad_y_thresh = cv2.threshold(grad_y, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Use morphological operations to connect and strengthen line structures
        # For horizontal lines: use horizontal kernel on vertical gradient
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        horizontal_lines_img = cv2.morphologyEx(grad_y_thresh, cv2.MORPH_CLOSE, h_kernel)
        horizontal_lines_img = cv2.morphologyEx(horizontal_lines_img, cv2.MORPH_OPEN, h_kernel)

        # For vertical lines: use vertical kernel on horizontal gradient
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
        vertical_lines_img = cv2.morphologyEx(grad_x_thresh, cv2.MORPH_CLOSE, v_kernel)
        vertical_lines_img = cv2.morphologyEx(vertical_lines_img, cv2.MORPH_OPEN, v_kernel)

        # Project to find line positions
        h_projection = np.sum(horizontal_lines_img, axis=1)
        v_projection = np.sum(vertical_lines_img, axis=0)

        # Find peaks in projections
        horizontal_lines = self._find_line_peaks(h_projection)
        vertical_lines = self._find_line_peaks(v_projection)

        if self.debug:
            print(f"Gradient method: {len(horizontal_lines)} H-lines, {len(vertical_lines)} V-lines")

        return horizontal_lines, vertical_lines

    def detect_grid_lines_morphological(self, image: np.ndarray) -> Tuple[List[int], List[int]]:
        """
        Morphological grid line detection using range-based thresholding

        Returns:
            (horizontal_lines, vertical_lines): Lists of y and x coordinates
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # CRITICAL FIX: Use range-based thresholding
        # ECG grid lines are in a specific brightness range (not pure white, not dark signal)
        # Typical values: Grid=200-245, Background/White=245-255, Signal=0-180

        # Analyze image to find grid range adaptively
        mean_val = np.mean(gray)

        if mean_val > 200:  # Bright image (clean digital)
            # Grid is slightly darker than pure white background
            lower_grid = 200
            upper_grid = 245
        elif mean_val > 150:  # Medium brightness (scanned)
            # Grid may be more visible
            lower_grid = 150
            upper_grid = 230
        else:  # Dark image (unusual)
            lower_grid = 100
            upper_grid = 200

        # Create mask for pixels in grid range
        grid_mask = cv2.inRange(gray, lower_grid, upper_grid)

        if self.debug:
            print(f"Grid range thresholding: [{lower_grid}, {upper_grid}], mean={mean_val:.1f}")

        # Detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        horizontal_lines_img = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, horizontal_kernel)

        # Detect vertical lines
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
        vertical_lines_img = cv2.morphologyEx(grid_mask, cv2.MORPH_OPEN, vertical_kernel)

        # Find line positions using projection
        h_projection = np.sum(horizontal_lines_img, axis=1)
        v_projection = np.sum(vertical_lines_img, axis=0)

        # Find grid lines using peak detection
        horizontal_lines = self._find_line_peaks(h_projection)
        vertical_lines = self._find_line_peaks(v_projection)

        return horizontal_lines, vertical_lines

    def _cluster_lines(self, lines: np.ndarray, min_distance: int = 5) -> List[int]:
        """Group nearby lines into clusters and return cluster centers"""
        if len(lines) == 0:
            return []

        clusters = []
        current_cluster = [lines[0]]

        for line in lines[1:]:
            if line - current_cluster[-1] <= min_distance:
                current_cluster.append(line)
            else:
                # Save cluster center
                clusters.append(int(np.mean(current_cluster)))
                current_cluster = [line]

        # Don't forget last cluster
        clusters.append(int(np.mean(current_cluster)))

        return clusters

    def _find_line_peaks(self, projection: np.ndarray) -> List[int]:
        """
        Find peaks in projection that correspond to grid lines

        Uses a combination of:
        1. High threshold to find strong peaks (actual grid lines)
        2. Local maxima detection to handle varying intensities
        """
        if len(projection) == 0 or np.max(projection) == 0:
            return []

        # Strategy 1: Find positions above a high threshold (90% of max)
        # This gets the strongest grid lines
        threshold_high = np.max(projection) * 0.9
        strong_peaks = np.where(projection > threshold_high)[0]

        if len(strong_peaks) > 0:
            # Cluster strong peaks (grid lines can be 2-3 pixels wide)
            strong_peaks_clustered = self._cluster_lines(strong_peaks, min_distance=2)

            # If we found a reasonable number of lines, return them
            if len(strong_peaks_clustered) > 10:
                return strong_peaks_clustered

        # Strategy 2: Use local maxima detection
        # Find points where projection is higher than neighbors
        # This works better for degraded images with lower contrast
        threshold_medium = np.max(projection) * 0.5

        peaks = []
        window = 3  # Look at neighbors within this window

        for i in range(window, len(projection) - window):
            if projection[i] > threshold_medium:
                # Check if this is a local maximum
                is_peak = True
                for offset in range(1, window + 1):
                    if projection[i] < projection[i - offset] or projection[i] < projection[i + offset]:
                        is_peak = False
                        break

                if is_peak:
                    peaks.append(i)

        # Cluster peaks that are very close together
        if len(peaks) > 0:
            peaks = self._cluster_lines(np.array(peaks), min_distance=2)

        return peaks if len(peaks) > 0 else strong_peaks_clustered if len(strong_peaks_clustered) > 0 else []

    def estimate_grid_spacing(self, horizontal_lines: List[int],
                             vertical_lines: List[int]) -> Dict[str, float]:
        """
        Estimate the grid spacing in pixels

        Returns:
            Dict with 'pixels_per_small_box_h', 'pixels_per_small_box_v', etc.
        """
        # Calculate spacing between consecutive lines
        h_diffs = np.diff(horizontal_lines)
        v_diffs = np.diff(vertical_lines)

        # Most common spacing should be small boxes (1mm)
        # Large boxes (5mm) will appear every 5th line
        h_spacing = np.median(h_diffs) if len(h_diffs) > 0 else 20
        v_spacing = np.median(v_diffs) if len(v_diffs) > 0 else 20

        spacing = {
            'pixels_per_small_box_h': h_spacing,
            'pixels_per_small_box_v': v_spacing,
            'pixels_per_mm_h': h_spacing / self.calibration.small_box_mm,
            'pixels_per_mm_v': v_spacing / self.calibration.small_box_mm,
        }

        if self.debug:
            print(f"Grid spacing (pixels per small box): H={h_spacing:.1f}, V={v_spacing:.1f}")
            print(f"Pixels per mm: H={spacing['pixels_per_mm_h']:.1f}, V={spacing['pixels_per_mm_v']:.1f}")

        return spacing

    def detect_lead_regions(self, image: np.ndarray,
                           horizontal_lines: List[int],
                           vertical_lines: List[int]) -> List[LeadRegion]:
        """
        Detect bounding boxes for each of the 12 leads

        Strategy:
        - Standard ECG has 4 rows
        - First 3 rows have 4 leads each
        - Last row has long rhythm strip (Lead II)
        """
        regions = []

        img_height, img_width = image.shape[:2]

        # Detect row boundaries with intelligent fallback
        row_boundaries = self._detect_row_boundaries(image, horizontal_lines)

        # Detect column boundaries with intelligent fallback
        col_boundaries = self._detect_column_boundaries(image, vertical_lines)

        if self.debug:
            print(f"Row boundaries: {row_boundaries}")
            print(f"Column boundaries: {col_boundaries}")

        # Create regions for first 3 rows (4 leads each)
        for row_idx in range(3):
            for col_idx in range(4):
                lead_name = self.LEAD_LAYOUT[row_idx][col_idx]

                region = LeadRegion(
                    lead_name=lead_name,
                    x=col_boundaries[col_idx],
                    y=row_boundaries[row_idx],
                    width=col_boundaries[col_idx + 1] - col_boundaries[col_idx],
                    height=row_boundaries[row_idx + 1] - row_boundaries[row_idx],
                    row=row_idx,
                    col=col_idx
                )
                regions.append(region)

        # Last row is special - long Lead II rhythm strip
        rhythm_strip = LeadRegion(
            lead_name='II',  # This is the long version
            x=0,
            y=row_boundaries[3],
            width=img_width,
            height=row_boundaries[4] - row_boundaries[3],
            row=3,
            col=0
        )
        regions.append(rhythm_strip)

        return regions

    def _detect_row_boundaries(self, image: np.ndarray, horizontal_lines: List[int]) -> List[int]:
        """
        Robustly detect row boundaries for ECG lead regions

        Returns: [top, row1_bottom, row2_bottom, row3_bottom, image_bottom]
        """
        img_height = image.shape[0]

        # Standard ECG layout: ~5-10% header, then 4 equal rows
        # Estimate header size (look for first significant content)
        header_height = int(img_height * 0.05)  # Default 5%

        # If we have good horizontal line detection, use it
        if len(horizontal_lines) >= 50:
            # Find the first major gap that indicates end of header
            # Header typically has text/metadata, then empty space before first lead
            h_diffs = np.diff(horizontal_lines)
            median_diff = np.median(h_diffs)

            # Look for large gaps (>3x median spacing)
            large_gaps = np.where(h_diffs > median_diff * 3)[0]

            if len(large_gaps) >= 3:
                # Take the first large gap as end of header
                header_end = horizontal_lines[large_gaps[0]]

                # Use subsequent large gaps to define row boundaries
                potential_boundaries = [header_end] + [horizontal_lines[i+1] for i in large_gaps[1:4]]

                if len(potential_boundaries) >= 4:
                    row_boundaries = [0] + potential_boundaries[:3] + [img_height]
                    # Validate boundaries are reasonable
                    if self._validate_row_boundaries(row_boundaries, img_height):
                        return row_boundaries

        # Fallback: Use geometric division
        # Account for header space (typically 5-10% of image)
        usable_height = img_height - header_height
        row_height = usable_height // 4

        row_boundaries = [
            0,
            header_height + row_height,
            header_height + row_height * 2,
            header_height + row_height * 3,
            img_height
        ]

        return row_boundaries

    def _detect_column_boundaries(self, image: np.ndarray, vertical_lines: List[int]) -> List[int]:
        """
        Robustly detect column boundaries for ECG lead regions

        Returns: [left, col1_right, col2_right, col3_right, image_right]
        """
        img_width = image.shape[1]

        # If we have good vertical line detection, use it
        if len(vertical_lines) >= 50:
            # Look for major vertical divisions
            v_diffs = np.diff(vertical_lines)
            median_diff = np.median(v_diffs)

            # Large gaps indicate column separations (>3x median)
            large_gaps = np.where(v_diffs > median_diff * 3)[0]

            if len(large_gaps) >= 3:
                # Found 3 major separators = 4 columns
                col_boundaries = [0] + [vertical_lines[i+1] for i in large_gaps[:3]] + [img_width]

                # Validate boundaries are reasonable
                if self._validate_column_boundaries(col_boundaries, img_width):
                    return col_boundaries

        # Fallback: Equal division into 4 columns
        col_width = img_width // 4
        col_boundaries = [i * col_width for i in range(5)]

        return col_boundaries

    def _validate_row_boundaries(self, boundaries: List[int], img_height: int) -> bool:
        """Check if row boundaries are reasonable"""
        if len(boundaries) != 5:
            return False

        # Check boundaries are in order
        if boundaries != sorted(boundaries):
            return False

        # Check first and last match image dimensions
        if boundaries[0] != 0 or boundaries[-1] != img_height:
            return False

        # Check row heights are somewhat uniform (within 2x)
        heights = [boundaries[i+1] - boundaries[i] for i in range(len(boundaries)-1)]
        min_height, max_height = min(heights), max(heights)

        if max_height > min_height * 2:
            return False

        return True

    def _validate_column_boundaries(self, boundaries: List[int], img_width: int) -> bool:
        """Check if column boundaries are reasonable"""
        if len(boundaries) != 5:
            return False

        # Check boundaries are in order
        if boundaries != sorted(boundaries):
            return False

        # Check first and last match image dimensions
        if boundaries[0] != 0 or boundaries[-1] != img_width:
            return False

        # Check column widths are somewhat uniform (within 1.5x)
        widths = [boundaries[i+1] - boundaries[i] for i in range(len(boundaries)-1)]
        min_width, max_width = min(widths), max(widths)

        if max_width > min_width * 1.5:
            return False

        return True

    def visualize_regions(self, image: np.ndarray, regions: List[LeadRegion],
                         horizontal_lines: List[int] = None,
                         vertical_lines: List[int] = None) -> np.ndarray:
        """Draw detected regions and grid lines on image for debugging"""
        vis_img = image.copy()

        # Draw grid lines if provided
        if horizontal_lines is not None:
            for y in horizontal_lines:
                cv2.line(vis_img, (0, y), (vis_img.shape[1], y), (255, 0, 0), 1)

        if vertical_lines is not None:
            for x in vertical_lines:
                cv2.line(vis_img, (x, 0), (x, vis_img.shape[0]), (255, 0, 0), 1)

        # Draw lead regions
        for region in regions:
            # Draw rectangle
            cv2.rectangle(vis_img,
                         (region.x, region.y),
                         (region.x + region.width, region.y + region.height),
                         (0, 255, 0), 2)

            # Add label
            label_pos = (region.x + 10, region.y + 30)
            cv2.putText(vis_img, region.lead_name, label_pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return vis_img


def preprocess_ecg_image(image_path: str, debug: bool = True) -> Dict:
    """
    Complete preprocessing pipeline for an ECG image

    Args:
        image_path: Path to ECG image
        debug: Whether to print debug information

    Returns:
        Dictionary containing:
            - image: Original image
            - horizontal_lines: Detected horizontal grid lines
            - vertical_lines: Detected vertical grid lines
            - grid_spacing: Grid spacing parameters
            - regions: List of LeadRegion objects
            - visualization: Image with overlaid detections
    """
    preprocessor = ECGPreprocessor(debug=debug)

    # Load image
    image = preprocessor.load_image(image_path)

    # Detect grid
    horizontal_lines, vertical_lines = preprocessor.detect_grid_lines(image)

    # Estimate grid spacing
    grid_spacing = preprocessor.estimate_grid_spacing(horizontal_lines, vertical_lines)

    # Detect lead regions
    regions = preprocessor.detect_lead_regions(image, horizontal_lines, vertical_lines)

    # Create visualization
    visualization = preprocessor.visualize_regions(image, regions, horizontal_lines, vertical_lines)

    return {
        'image': image,
        'horizontal_lines': horizontal_lines,
        'vertical_lines': vertical_lines,
        'grid_spacing': grid_spacing,
        'regions': regions,
        'visualization': visualization,
        'calibration': preprocessor.calibration
    }
