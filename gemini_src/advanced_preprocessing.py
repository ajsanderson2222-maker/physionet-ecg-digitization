"""
Advanced preprocessing techniques for severely degraded ECG images
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def enhance_grid_lines(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Enhance grid lines using multiple techniques:
    1. Color-based grid isolation (pink/red grid detection)
    2. Morphological operations to enhance lines
    3. Contrast enhancement
    """
    # Convert to grayscale if color
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Also try to isolate pink/red grid lines in HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Pink/red grid lines typically in these ranges
        # Range 1: Red-pink
        lower_pink1 = np.array([0, 30, 100])
        upper_pink1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv, lower_pink1, upper_pink1)

        # Range 2: Pink-magenta
        lower_pink2 = np.array([150, 30, 100])
        upper_pink2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv, lower_pink2, upper_pink2)

        # Combine masks
        grid_mask = cv2.bitwise_or(mask1, mask2)

        if debug:
            print(f"Grid mask coverage: {np.sum(grid_mask > 0) / grid_mask.size * 100:.1f}%")

        # If we found significant grid (>1% of image), use color-enhanced version
        if np.sum(grid_mask > 0) > 0.01 * grid_mask.size:
            # Enhance the grid lines
            enhanced = cv2.bitwise_and(gray, gray, mask=grid_mask)
            # Invert so grid lines are bright
            enhanced = 255 - enhanced
            gray = enhanced
    else:
        gray = image.copy()

    # Apply CLAHE for local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    return enhanced


def remove_ecg_signal(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Remove the ECG signal curve to isolate grid lines
    ECG signal is typically thicker and darker than grid lines
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # Apply morphological opening to remove thin lines (grid) and keep thick lines (ECG)
    # Use a small kernel to capture ECG signal
    kernel_ecg = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    ecg_signal = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel_ecg)

    # Now use larger kernel to isolate just the grid
    kernel_grid = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))  # Vertical
    vertical_grid = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_grid)

    kernel_grid = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))  # Horizontal
    horizontal_grid = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_grid)

    # Combine grid lines
    grid_only = cv2.add(vertical_grid, horizontal_grid)

    return grid_only


def adaptive_threshold_grid(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Use adaptive thresholding to handle non-uniform lighting
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)

    return binary


def perspective_correction_aggressive(image: np.ndarray, debug: bool = False) -> Tuple[np.ndarray, bool]:
    """
    More aggressive perspective correction that tries multiple methods
    """
    # Try standard document detection first
    from document_detector import detect_document_contour, four_point_transform

    corners = detect_document_contour(image, debug=debug)

    if corners is not None:
        try:
            warped = four_point_transform(image, corners)
            return warped, True
        except:
            pass

    # If that fails, try finding the ECG paper based on color
    if len(image.shape) == 3:
        # ECG paper is typically white/light colored
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Detect white/light regions (the paper)
        lower_white = np.array([0, 0, 180])
        upper_white = np.array([180, 30, 255])
        mask = cv2.inRange(hsv, lower_white, upper_white)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) > 0:
            # Get largest contour
            largest = max(contours, key=cv2.contourArea)

            # Check if it's significant
            area = cv2.contourArea(largest)
            img_area = image.shape[0] * image.shape[1]

            if area > 0.3 * img_area:
                # Approximate to quadrilateral
                peri = cv2.arcLength(largest, True)
                approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

                if len(approx) == 4:
                    try:
                        warped = four_point_transform(image, approx.reshape(4, 2))
                        if debug:
                            print("Used color-based document detection")
                        return warped, True
                    except:
                        pass

    return image, False


def multi_scale_grid_enhancement(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Enhance grid at multiple scales and combine
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()

    # Build Gaussian pyramid
    scales = []
    temp = gray.copy()

    for i in range(3):
        scales.append(temp)
        temp = cv2.pyrDown(temp)

    # Process each scale
    enhanced_scales = []
    for scale in scales:
        # Apply morphological gradient to highlight edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        gradient = cv2.morphologyEx(scale, cv2.MORPH_GRADIENT, kernel)
        enhanced_scales.append(gradient)

    # Upsample and combine
    result = enhanced_scales[0]
    for i in range(1, len(enhanced_scales)):
        upsampled = enhanced_scales[i]
        for _ in range(i):
            upsampled = cv2.pyrUp(upsampled)

        # Resize to match original
        upsampled = cv2.resize(upsampled, (result.shape[1], result.shape[0]))
        result = cv2.addWeighted(result, 0.5, upsampled, 0.5, 0)

    return result


def preprocess_degraded_aggressive(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Aggressive preprocessing pipeline for severely degraded images

    Steps:
    1. Aggressive perspective correction
    2. Grid line enhancement (color-based)
    3. Multi-scale enhancement
    4. Adaptive thresholding
    5. Resize to standard dimensions
    """
    if debug:
        print("=== Aggressive Preprocessing Pipeline ===")

    # Step 1: Aggressive perspective correction
    corrected, success = perspective_correction_aggressive(image, debug=debug)
    if success and debug:
        print("✓ Perspective correction successful")

    # Step 2: Enhance grid lines using color
    enhanced = enhance_grid_lines(corrected, debug=debug)

    # Step 3: Multi-scale enhancement
    multi_scale = multi_scale_grid_enhancement(enhanced, debug=debug)

    # Step 4: Resize to standard dimensions
    STANDARD_HEIGHT = 1700
    STANDARD_WIDTH = 2200

    if multi_scale.shape[:2] != (STANDARD_HEIGHT, STANDARD_WIDTH):
        resized = cv2.resize(multi_scale, (STANDARD_WIDTH, STANDARD_HEIGHT),
                            interpolation=cv2.INTER_AREA)
    else:
        resized = multi_scale

    # Convert back to BGR for consistency with other code
    if len(resized.shape) == 2:
        resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    return resized


def preprocess_with_dewarping(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Alternative preprocessing focusing on removing warping/distortion
    Uses line detection and interpolation to dewarp grid
    """
    if debug:
        print("=== Dewarping-based Preprocessing ===")

    # Perspective correction
    corrected, _ = perspective_correction_aggressive(image, debug=debug)

    # Enhance contrast
    if len(corrected.shape) == 3:
        lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    else:
        enhanced = corrected

    # Resize to standard
    STANDARD_HEIGHT = 1700
    STANDARD_WIDTH = 2200
    result = cv2.resize(enhanced, (STANDARD_WIDTH, STANDARD_HEIGHT),
                       interpolation=cv2.INTER_CUBIC)

    return result
