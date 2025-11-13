import os
import time
from typing import Union, Tuple, List, Optional, Dict, Any
from PIL import Image
import numpy as np
import logging

logger = logging.getLogger(__name__)


def preprocess_image(image_path):
    image = Image.open(image_path)
    image = image.resize((640, 640))
    image = image.convert("RGB")
    image = np.array(image)
    return image


def static_split_image(image: np.ndarray, ratio: float = 0.5) -> tuple:
    """
    Split a numpy image into two sides.

    Args:
        image: numpy array of shape (H, W, C) or (H, W)
        ratio: Split ratio for the first part (0.0 to 1.0). Default is 0.5 (50/50 split).
    Returns:
        tuple: (first part, second part) as numpy arrays
    """
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"ratio must be between 0.0 and 1.0, got {ratio}")
    if image.shape[1] < 2:
        raise ValueError(f"image width must be greater than 1, got {image.shape[1]}")
    split_point = int(image.shape[1] * ratio)
    left = image[:, :split_point]
    right = image[:, split_point:]
    return left, right


def create_zone_data(detections: List[Dict[str, Any]], total_clo_value: Optional[float] = None) -> Dict[str, Any]:
    """Create a zone data dictionary."""
    return {"detections": detections, "total_clo_value": total_clo_value}


# Response model as dictionary
def create_inference_response(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Create an inference response dictionary."""
    return {"left": left, "right": right}


# Detection result as dictionary
def create_detection_result(
    class_id: int,
    class_name: str,
    confidence: float,
    bbox: List[float],
    clo_value: Optional[float] = None,
    zone: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a detection result dictionary."""
    return {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence,
        "bbox": bbox,  # [x1, y1, x2, y2]
        "clo_value": clo_value,
        "zone": zone,  # "left" or "right"
    }


def debug_save_split_images(left_array: np.ndarray, right_array: np.ndarray, img_input: Union[str, bytes, None] = None):
    """
    Debug function to save split images for verification.

    Args:
        left_array: Left split image as numpy array
        right_array: Right split image as numpy array
        img_input: Original image input (for generating output filename)
    """

    debug_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "debug_output")
    os.makedirs(debug_dir, exist_ok=True)

    # Generate output filenames
    if isinstance(img_input, str):
        base_name = os.path.splitext(os.path.basename(img_input))[0]
    else:
        base_name = "split_image"

    left_path = os.path.join(debug_dir, f"{base_name}_left.jpg")
    right_path = os.path.join(debug_dir, f"{base_name}_right.jpg")

    # Convert numpy arrays to PIL Images and save
    left_img = Image.fromarray(left_array.astype(np.uint8))
    right_img = Image.fromarray(right_array.astype(np.uint8))

    left_img.save(left_path, quality=95)
    right_img.save(right_path, quality=95)

    return left_path, right_path


def detect_and_crop_faces(image: np.ndarray, detection_handler=None) -> Tuple[int, List[np.ndarray], List[dict]]:
    """
    Detect faces in an image and crop them into separate images.

    Args:
        image (np.ndarray): Input image as numpy array.
        detection_handler: Optional face detection handler (e.g., SCRFD detector).
                          If None, returns empty results.

    Returns:
        tuple: A tuple containing:
            - int: Number of faces detected.
            - list of np.ndarray: List of cropped face images as NumPy arrays.
            - list of dict: List of face information dictionaries.
    """
    start_time = time.time()

    if image is None:
        raise ValueError("Image is None")

    if detection_handler is None:
        logger.warning("Face detection handler not provided, returning empty results")
        return 0, [], []

    try:
        # Todo: remove this after debugging
        # Common SCRFD input sizes: (640, 640) or (512, 512)
        if hasattr(detection_handler, "input_size") and detection_handler.input_size is None:
            # Default input size for SCRFD models
            input_size = (640, 640)
            logger.debug(f"Using default input_size {input_size} for face detection")
        else:
            # Pass None to use detector's self.input_size if it's set
            input_size = None

        # detect() returns (det, kpss) where:
        # - det: numpy array of shape (N, 5) with [x1, y1, x2, y2, confidence] for each detection
        # - kpss: numpy array of shape (N, 5, 2) with landmarks, or None
        det, kpss = detection_handler.detect(image, input_size=input_size, max_num=0)

        logger.debug(f"SCRFD detect() returned det shape={det.shape}, kpss={type(kpss) if kpss is not None else None}")
        if kpss is not None:
            logger.debug(f"SCRFD kpss shape={kpss.shape}")
    except Exception as e:
        error_msg = f"Error during face detection: {str(e)}"
        logger.error(error_msg)
        # Todo: remove this after debugging
        import traceback

        logger.error(f"Traceback: {traceback.format_exc()}")
        # Also print to console for debugging
        print(f"ERROR: {error_msg}")
        print(f"Traceback:\n{traceback.format_exc()}")
        det = np.empty((0, 5), dtype=np.float32)
        kpss = None

    detection_time = time.time() - start_time

    # Count faces from det array
    num_faces = det.shape[0] if len(det.shape) > 0 and det.shape[0] > 0 else 0
    logger.info(f"[DETECT] Face detection completed: {num_faces} faces found in {detection_time:.3f}s")

    # Debug: Log detection details
    logger.info(f"[DETECT] Detection array shape: {det.shape}")
    if num_faces > 0:
        for i in range(min(5, num_faces)):  # Log first 5 faces
            x1, y1, x2, y2, conf = det[i]
            logger.info(f"[DETECT] Bbox {i}: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}] conf={conf:.3f}")

    cropped_faces = []
    face_info_list = []

    # Parse detections into bboxes and landmarks
    bbox_faces = []
    landmark_faces = []

    if num_faces > 0:
        # det is shape (N, 5) - convert each row to (1, 5) format
        logger.info(f"[DETECT] Found {num_faces} bounding boxes")
        for i in range(num_faces):
            bbox_faces.append(det[i : i + 1])  # Shape: (1, 5)

        # kpss is shape (N, 5, 2) if available
        if kpss is not None and kpss.shape[0] > 0:
            logger.info(f"[DETECT] Found {kpss.shape[0]} landmark sets")
            for i in range(kpss.shape[0]):
                landmark_faces.append(kpss[i : i + 1])  # Shape: (1, 5, 2)

    logger.info(f"[DETECT] Parsed {len(bbox_faces)} bboxes and {len(landmark_faces)} landmark sets")

    # Process each detected face
    for i, bbox_face in enumerate(bbox_faces):
        x1, y1, x2, y2, confidence = bbox_face[0]
        bbox = np.array([x1, y1, x2, y2])
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)

        cropped_face = image[y1:y2, x1:x2]
        if cropped_face.size > 0:  # Only add non-empty crops
            landmarks = None
            if i < len(landmark_faces):
                landmarks = landmark_faces[i][0]  # Shape: (5, 2)
                # Adjust landmark coordinates relative to cropped face
                landmarks = landmarks.copy()
                landmarks[:, 0] -= x1  # Adjust x coordinates
                landmarks[:, 1] -= y1  # Adjust y coordinates

            cropped_faces.append(cropped_face)

            # Create face info dict for compatibility
            face_info = {
                "bbox": bbox,
                "score": float(confidence),
                "landmark": landmarks,
            }
            face_info_list.append(face_info)
        else:
            logger.warning(f"[CROP] Empty crop for face {i}, skipping")

    logger.info(f"[CROP] Successfully cropped {len(cropped_faces)} face regions")
    return len(cropped_faces), cropped_faces, face_info_list


def dynamic_split_by_faces(
    image: np.ndarray, detection_handler=None, fallback_ratio: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """
    Split image dynamically based on face positions. If faces are detected, uses the
    midpoint between faces to determine split point. Falls back to fixed ratio if no faces.

    Args:
        image: numpy array of shape (H, W, C)
        detection_handler: Optional face detection handler (e.g., SCRFD detector)
        fallback_ratio: Split ratio to use if face detection fails (default: 0.5)

    Returns:
        tuple: (left_array, right_array, split_ratio_used)
    """
    if detection_handler is None:
        logger.info("No face detection handler provided, using fallback ratio split")
        left_array, right_array = static_split_image(image, ratio=fallback_ratio)
        return left_array, right_array, fallback_ratio

    try:
        num_faces, cropped_faces, face_info_list = detect_and_crop_faces(image, detection_handler)

        if num_faces < 2:
            logger.info(f"Only {num_faces} face(s) detected, using fallback ratio split")
            left_array, right_array = static_split_image(image, ratio=fallback_ratio)
            return left_array, right_array, fallback_ratio

        # Get face centers (x-coordinate)
        face_centers = []
        for face_info in face_info_list:
            bbox = face_info["bbox"]
            # bbox format: [x1, y1, x2, y2]
            center_x = (bbox[0] + bbox[2]) / 2.0
            face_centers.append(center_x)

        # Sort faces by x-position (left to right)
        face_centers.sort()

        # Use midpoint between leftmost and rightmost faces
        if len(face_centers) >= 2:
            # Find split point between leftmost and rightmost faces
            leftmost_face_center = face_centers[0]
            rightmost_face_center = face_centers[-1]
            split_x = (leftmost_face_center + rightmost_face_center) / 2.0

            # Convert to ratio
            split_ratio = split_x / image.shape[1]

            # Ensure split ratio is reasonable (between 0.2 and 0.8)
            split_ratio = max(0.2, min(0.8, split_ratio))

            logger.info(f"Dynamic split based on {num_faces} faces: split at x={split_x:.1f} (ratio={split_ratio:.3f})")

            left_array, right_array = static_split_image(image, ratio=split_ratio)
            return left_array, right_array, split_ratio
        else:
            logger.warning("Could not determine split point from faces, using fallback")
            left_array, right_array = static_split_image(image, ratio=fallback_ratio)
            return left_array, right_array, fallback_ratio

    except Exception as e:
        logger.error(f"Error in dynamic face splitting: {e}, using fallback ratio")
        left_array, right_array = static_split_image(image, ratio=fallback_ratio)
        return left_array, right_array, fallback_ratio
