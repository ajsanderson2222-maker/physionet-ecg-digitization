"""
Detect and extract ECG document from photographed/scanned images
Handles perspective distortion, rotation, and cropping
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def detect_document_contour(image: np.ndarray, debug: bool = False) -> Optional[np.ndarray]:
    """
    Detect the largest rectangular contour (the ECG document)
    Improved for better corner detection on skewed images

    Returns:
        corners: 4 corner points of the document, or None if not found
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Apply adaptive thresholding for better edge detection on varying lighting
    # This helps with photos that have shadows or uneven lighting
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Use adaptive threshold to handle varying lighting
    adaptive_thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Also try regular Canny
    edges_canny = cv2.Canny(blurred, 50, 150)
    
    # Combine both methods
    edges = cv2.bitwise_or(edges_canny, adaptive_thresh)

    # Dilate edges to close gaps (more aggressive for better contour detection)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.erode(edges, kernel, iterations=1)  # Erode slightly to smooth

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    # Sort by area and get largest contours
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Try to find a quadrilateral contour
    img_area = image.shape[0] * image.shape[1]
    
    for contour in contours[:10]:  # Check top 10 largest
        area = cv2.contourArea(contour)
        
        # Check if area is significant but not the whole image
        # ECG paper should be 20-95% of image (not 99%+ which is likely the whole image)
        if area < 0.2 * img_area or area > 0.95 * img_area:
            continue
        
        # Try multiple approximation levels to find a quadrilateral
        peri = cv2.arcLength(contour, True)
        
        # Try progressively looser approximations
        for epsilon_factor in [0.02, 0.03, 0.05, 0.08]:
            approx = cv2.approxPolyDP(contour, epsilon_factor * peri, True)
            
            # Check if it's a quadrilateral
            if len(approx) == 4:
                approx_area = cv2.contourArea(approx)
                # ECG paper should be 20-95% of image
                if 0.2 * img_area < approx_area < 0.95 * img_area:
                    if debug:
                        print(f"Found document contour: area={approx_area/img_area*100:.1f}% of image, epsilon={epsilon_factor:.3f}")
                    return approx.reshape(4, 2)
        
        # If we have 5-8 points, try to find the best 4 corners
        # This handles cases where the document has slightly rounded corners
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.08 * peri, True)
        
        # Check for polygons with 5-8 points (rounded corners)
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.08 * peri, True)
        
        if 5 <= len(approx) <= 8:
            # Use minAreaRect to get a bounding rectangle, then get its corners
            # This gives us a perfect rectangle even if corners are rounded
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box_area = cv2.contourArea(box)
            
            # ECG paper should be 20-95% of image
            if 0.2 * img_area < box_area < 0.95 * img_area:
                if debug:
                    print(f"Found document using minAreaRect: area={box_area/img_area*100:.1f}% of image")
                return box.astype(np.float32)

    if debug:
        print("No suitable document contour found")

    return None


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order points in consistent order: top-left, top-right, bottom-right, bottom-left
    """
    rect = np.zeros((4, 2), dtype="float32")

    # Sum: top-left has smallest sum, bottom-right has largest
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Diff: top-right has smallest diff, bottom-left has largest
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def four_point_transform(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Apply perspective transform to get top-down view of document
    Ensures perfectly rectangular output (no skew)
    """
    # Order the corners
    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    # Compute width of the new image (use average for more stable result)
    # This ensures the output is perfectly rectangular
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    avgWidth = (widthA + widthB) / 2.0
    maxWidth = int(round(avgWidth))

    # Compute height of the new image (use average for more stable result)
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    avgHeight = (heightA + heightB) / 2.0
    maxHeight = int(round(avgHeight))
    
    # Ensure minimum dimensions
    maxWidth = max(maxWidth, 100)
    maxHeight = max(maxHeight, 100)

    # Construct destination points for perfectly rectangular "birds eye view"
    # Ensure perfect rectangle (no skew)
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # Compute perspective transform matrix
    M = cv2.getPerspectiveTransform(rect, dst)
    
    # Apply transform
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight), 
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(255, 255, 255) if len(image.shape) == 3 else 255)

    # Post-process: Correct any remaining rotation/skew using grid lines
    # This ensures the document is perfectly aligned
    warped = correct_rotation_from_grid(warped)

    return warped


def correct_rotation_from_grid(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Correct any remaining rotation/skew by detecting grid lines and aligning them
    Focuses on detecting if skew is more than 85° (where 90° is perfectly orthogonal)
    
    Args:
        image: Image that may have rotation/skew
        debug: Print debug info
    
    Returns:
        Corrected image with grid lines perfectly horizontal/vertical
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    # Detect horizontal lines using Hough transform
    edges = cv2.Canny(gray, 30, 100, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=100, maxLineGap=30)
    
    if lines is None or len(lines) < 3:
        if debug:
            print(f"  Not enough lines detected ({len(lines) if lines is not None else 0})")
        return image
    
    # Limit number of lines
    if len(lines) > 200:
        lines = lines[:200]
    
    # Calculate angles of horizontal lines
    h_angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = x2 - x1
        dy = y2 - y1
        
        # Only consider lines that are more horizontal than vertical
        if abs(dx) > abs(dy) * 1.5:
            angle = np.arctan2(dy, dx) * 180 / np.pi
            h_angles.append(angle)
    
    if len(h_angles) < 3:
        if debug:
            print(f"  Not enough horizontal lines ({len(h_angles)})")
        return image
    
    # Calculate median angle (more robust than mean)
    median_angle = np.median(h_angles)
    angle_deviation = abs(median_angle)
    
    if debug:
        print(f"  Detected rotation angle: {median_angle:.2f}° (deviation from 0°: {angle_deviation:.2f}°)")
    
    # Check if skew is significant: if deviation > 5° (i.e., angle < 85° or > 95°)
    # This means the image is not orthogonal
    # Check if skew is significant: if deviation > 5° (i.e., angle < 85° or > 95°)
    # This means the image is not orthogonal and needs correction
    if angle_deviation > 5.0:
        if debug:
            print(f"  ⚠ Significant skew detected ({angle_deviation:.2f}° > 5°), correcting rotation...")
        
        # Rotate by negative angle to correct (make horizontal lines horizontal)
        correction_angle = -median_angle
        
        # Get rotation matrix
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M_rot = cv2.getRotationMatrix2D(center, correction_angle, 1.0)
        
        # Calculate new dimensions to avoid cropping
        cos = np.abs(M_rot[0, 0])
        sin = np.abs(M_rot[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust rotation matrix for new center
        M_rot[0, 2] += (new_w / 2) - center[0]
        M_rot[1, 2] += (new_h / 2) - center[1]
        
        # Apply rotation
        corrected = cv2.warpAffine(image, M_rot, (new_w, new_h),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=(255, 255, 255) if len(image.shape) == 3 else 255)
        
        if debug:
            print(f"  ✓ Skew corrected: rotated by {correction_angle:.2f}°")
            print(f"    Image size: {image.shape[:2]} → {corrected.shape[:2]}")
        
        return corrected
    else:
        if debug:
            print(f"  ✓ Image is orthogonal (angle deviation {angle_deviation:.2f}° < 5°)")
    
    return image


def extract_document(image: np.ndarray, debug: bool = False) -> Tuple[np.ndarray, bool]:
    """
    Detect and extract ECG document from image

    Returns:
        (extracted_image, success)
        extracted_image: The rectified document, or original if detection failed
        success: True if document was detected and extracted
    """
    # Detect document contour
    corners = detect_document_contour(image, debug=debug)

    if corners is None:
        if debug:
            print("Document detection failed, using original image")
        return image, False

    # Apply perspective transform
    try:
        extracted = four_point_transform(image, corners)

        if debug:
            print(f"Document extracted: {extracted.shape}")

        return extracted, True
    except Exception as e:
        if debug:
            print(f"Perspective transform failed: {e}")
        return image, False


def preprocess_for_grid_detection(image: np.ndarray, debug: bool = False) -> np.ndarray:
    """
    Complete preprocessing pipeline for degraded images before grid detection

    1. Detect and extract document (if photographed/scanned)
    2. Resize to standard ECG dimensions (1700×2200)
    3. Apply mild denoising if needed

    Returns:
        Preprocessed image ready for FFT grid detection
    """
    # Standard ECG dimensions (based on clean -0001 images)
    STANDARD_HEIGHT = 1700
    STANDARD_WIDTH = 2200

    # Step 1: Try to extract document
    extracted, success = extract_document(image, debug=debug)

    if success and debug:
        print("✓ Document extracted successfully")

    # Step 2: Resize to standard dimensions if different
    current_height, current_width = extracted.shape[:2]

    if (current_height, current_width) != (STANDARD_HEIGHT, STANDARD_WIDTH):
        if debug:
            print(f"Resizing from {current_width}×{current_height} to {STANDARD_WIDTH}×{STANDARD_HEIGHT}")

        extracted = cv2.resize(extracted, (STANDARD_WIDTH, STANDARD_HEIGHT),
                               interpolation=cv2.INTER_AREA)

    # Step 3: Check if image is very noisy (low SNR)
    if len(extracted.shape) == 3:
        gray = cv2.cvtColor(extracted, cv2.COLOR_BGR2GRAY)
    else:
        gray = extracted

    # Estimate noise level
    noise_sigma = np.std(cv2.Laplacian(gray, cv2.CV_64F))

    if noise_sigma > 50:  # High noise
        if debug:
            print(f"High noise detected (σ={noise_sigma:.1f}), applying denoising")

        if len(extracted.shape) == 3:
            extracted = cv2.fastNlMeansDenoisingColored(extracted, None, h=10, hColor=10,
                                                         templateWindowSize=7, searchWindowSize=21)
        else:
            extracted = cv2.fastNlMeansDenoising(extracted, None, h=10,
                                                 templateWindowSize=7, searchWindowSize=21)

    return extracted
