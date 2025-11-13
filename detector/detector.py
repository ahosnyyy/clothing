import os
import sys
import io
import time
import logging
import threading
import numpy as np
from PIL import Image
from typing import List, Optional, Dict, Any, Tuple, Union
import torch
import yaml

from detector.utils.utils import debug_save_split_images

# Import configuration and CLO value processing functions
from .config import config
from .clo_processor import map_detections_to_clo, get_base_clo_value
from .postprocessor import get_postprocessor
from .utils import static_split_image, dynamic_split_by_faces, create_detection_result
from .utils import create_zone_data, create_inference_response
from .utils.face_detector import SCRFD


detector_logger = logging.getLogger(__name__)
# Global model variables
model_session = None  # PyTorch TorchScript model
class_names = []
_model_lock = threading.Lock()  # Lock to protect model loading from race conditions (if called from multiple threads)
face_detector = None  # Global face detection handler
_face_detector_lock = threading.Lock()


def load_class_names(yaml_file):
    try:
        with open(yaml_file, "r") as f:
            data = yaml.safe_load(f)

        # Extract category names and create a list indexed by ID
        categories = data.get("categories", {})

        # Find the maximum ID to determine list size
        max_id = max(categories.keys()) if categories else 0

        # Create a list where index corresponds to class ID
        labels = [""] * (max_id + 1)  # Initialize with empty strings

        for class_id, class_name in categories.items():
            labels[class_id] = class_name

        return labels
    except Exception as e:
        detector_logger.error(f"Error loading labels from {yaml_file}: {e}")
        return []


# Preprocess image
def preprocess_image(image_data, target_size=(640, 640)):
    """Preprocess image data"""
    # Convert bytes to PIL Image
    img = Image.open(io.BytesIO(image_data)).convert("RGB")
    orig_w, orig_h = img.size

    # Resize image
    img_resized = img.resize(target_size, Image.Resampling.LANCZOS)

    # Convert to numpy array and normalize to [0, 1]
    img_array = np.array(img_resized, dtype=np.float32) / 255.0

    # Transpose from HWC (Height, Width, Channel) to CHW (Channel, Height, Width)
    img_chw = np.transpose(img_array, (2, 0, 1))

    # Add batch dimension: (3, 640, 640) -> (1, 3, 640, 640)
    img_tensor = np.expand_dims(img_chw, axis=0)

    return img_tensor, (orig_w, orig_h)


def process_side_image(
    image_data: bytes,
    img_size: int = 640,
    conf_thres: float = 0.6,
    device: str = "cpu",
    torchscript_file: str = None,
    categories_file: str = None,
    source_id: str = "default",
    zone: str = "left",
) -> Dict[str, Any]:
    """
    Process a single side image (left or right split) and return zone data for that side.

    This function is similar to process_image but returns only create_zone_data for the
    entire side, without splitting into left/right zones. All detections from the side
    are returned together.

    Args:
        image_data: Raw image bytes for one side (left or right split)
        img_size: Input image size (default: 640)
        conf_thres: Confidence threshold for detections (default: 0.6)
        device: Device to use for inference - 'cpu' or 'gpu' (default: 'cpu')
        torchscript_file: Path to TorchScript model file (.pt) (uses config default if None)
        categories_file: Path to categories YAML file (uses config default if None)
        source_id: Unique identifier for the source (e.g., "left" or "right")

    Returns:
        Dictionary containing zone data with "detections" and "total_clo_value" keys
        (same format as create_zone_data)

    Raises:
        RuntimeError: If model loading or inference fails
    """
    try:
        # Load model if not already loaded
        load_model(torchscript_file, device, categories_file)

        # Preprocess image
        im_data, (orig_w, orig_h) = preprocess_image(image_data, (img_size, img_size))
        orig_size = np.array([[orig_w, orig_h]], dtype=np.int64)

        # Run inference with TorchScript model
        # Convert numpy to torch tensor
        im_tensor = torch.from_numpy(im_data)
        orig_size_tensor = torch.from_numpy(orig_size)

        # Set model to eval mode and disable gradients
        model_session.eval()
        with torch.no_grad():
            # Run inference
            output = model_session(im_tensor, orig_size_tensor)

        # Handle output format (could be tuple or single tensor)
        if isinstance(output, tuple):
            labels, boxes, scores = output
            # Convert torch tensors to numpy
            labels = labels.cpu().numpy()
            boxes = boxes.cpu().numpy()
            scores = scores.cpu().numpy()
        else:
            # If single tensor output, assume it's structured differently
            # This depends on your model's output format
            output_np = output.cpu().numpy()
            labels = output_np[0] if len(output_np.shape) > 1 else output_np
            boxes = output_np[1] if len(output_np) > 1 else output_np
            scores = output_np[2] if len(output_np) > 2 else output_np

        # Process detections
        detections = []
        for i in range(len(labels[0])):
            label = int(labels[0][i])
            score = float(scores[0][i])
            box = boxes[0][i]

            # Apply confidence threshold
            if score >= conf_thres:
                # Get class name
                class_name = class_names[label] if label < len(class_names) and class_names[label] else f"Class_{label}"

                detections.append(
                    create_detection_result(
                        class_id=label,
                        class_name=class_name,
                        confidence=score,
                        bbox=[float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    )
                )

        # Apply temporal postprocessing if enabled
        if config.postprocessing.enabled:
            postprocessor = get_postprocessor()
            detections = postprocessor.postprocess_with_cache(source_id, detections)
            detector_logger.debug(f"Applied postprocessing for source {source_id}")

        # Apply CLO value mapping post-processing
        if config.clo.enabled:
            detections, total_clo_value = map_detections_to_clo(detections, config.clo.values_file, zone=zone)
        else:
            total_clo_value = None

        # Return zone data for the entire side (all detections together)
        return create_zone_data(
            detections=detections,
            total_clo_value=total_clo_value if total_clo_value is not None and total_clo_value > 0 else None,
        )

    except Exception as e:
        raise RuntimeError(f"Inference failed: {str(e)}")


def _numpy_to_bytes(image_array: np.ndarray) -> bytes:
    """
    Convert a numpy image array to bytes.

    Args:
        image_array: numpy array of shape (H, W, C) with values in [0, 255] or [0, 1]

    Returns:
        bytes: Image data in PNG format
    """
    # Ensure values are in [0, 255] range
    if image_array.dtype != np.uint8:
        if image_array.max() <= 1.0:
            # Assume normalized [0, 1]
            image_array = (image_array * 255).astype(np.uint8)
        else:
            image_array = np.clip(image_array, 0, 255).astype(np.uint8)
    else:
        image_array = image_array.astype(np.uint8)

    # Convert to PIL Image
    if len(image_array.shape) == 2:
        # Grayscale
        img = Image.fromarray(image_array, mode="L")
    elif image_array.shape[2] == 3:
        # RGB
        img = Image.fromarray(image_array, mode="RGB")
    else:
        raise ValueError(f"Unsupported image shape: {image_array.shape}")

    # Convert to bytes
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    img_bytes.seek(0)
    return img_bytes.read()


def _read_image_data(img_input: Union[str, bytes, None]) -> bytes:
    """
    Helper function to read image data from various input types.

    Args:
        img_input: Can be str (path), bytes (image data), or None (default image)

    Returns:
        bytes: Raw image data
    """
    if img_input is None:
        # Use default image
        default_image_path = config.paths.default_image

        # Make path relative to detector script location
        if not os.path.isabs(default_image_path):
            detector_dir = os.path.dirname(os.path.abspath(__file__))
            default_image_path = os.path.join(detector_dir, default_image_path)

        detector_logger.info(f"Using default image: {default_image_path}")

        # Check if default image exists
        if not os.path.exists(default_image_path):
            raise FileNotFoundError(f"Default image file not found: {default_image_path}")

        # Read default image file
        try:
            with open(default_image_path, "rb") as f:
                image_data = f.read()
            detector_logger.debug(f"Successfully read default image file, size: {len(image_data)} bytes")
            return image_data
        except Exception as e:
            raise RuntimeError(f"Error reading default image file: {e}")

    elif isinstance(img_input, str):
        # Handle image path
        detector_logger.info(f"Processing image: {img_input}")

        # Check if image exists
        if not os.path.exists(img_input):
            raise FileNotFoundError(f"Image file not found: {img_input}")

        # Read image file
        try:
            with open(img_input, "rb") as f:
                image_data = f.read()
            detector_logger.debug(f"Successfully read image file, size: {len(image_data)} bytes")
            return image_data
        except Exception as e:
            raise RuntimeError(f"Error reading image file: {e}")

    elif isinstance(img_input, bytes):
        # Handle raw image data
        detector_logger.info("Processing raw image data")
        detector_logger.debug(f"Using provided image data, size: {len(img_input)} bytes")
        return img_input

    else:
        raise ValueError(
            f"Invalid img_input type: {type(img_input)}. Must be str (path), bytes (image data), or None (default image)"
        )


# Load face detection model
def load_face_detector(face_detection_model: str = None, device: str = "cpu"):
    """
    Load the face detection model (SCRFD) if not already loaded.

    Args:
        face_detection_model: Path to face detection ONNX model file (uses config default if None)
        device: Device to use for inference - 'cpu' or 'gpu' (default: 'cpu')

    Returns:
        SCRFD: Face detection handler instance or None if loading fails
    """
    global face_detector

    if face_detector is None:
        with _face_detector_lock:
            # Check again after acquiring lock
            if face_detector is None:
                try:
                    # Use config defaults if not provided
                    if face_detection_model is None:
                        face_detection_model = config.postprocessing.preprocessing.face_detection_model

                    # Check if the model file exists
                    model_path = face_detection_model

                    # Try different paths for the model file
                    detector_dir = os.path.dirname(os.path.abspath(__file__))
                    if not os.path.exists(model_path):
                        # Try relative to detector directory
                        alt_model_path = os.path.join(detector_dir, face_detection_model)
                        if os.path.exists(alt_model_path):
                            model_path = alt_model_path
                            detector_logger.info(f"Using face detection model from detector directory: {model_path}")
                        else:
                            # Try to download the model from S3
                            detector_logger.info(
                                "Face detection model not found locally. Attempting to download from S3..."
                            )
                            try:
                                from .download_model import S3ModelDownloader

                                downloader = S3ModelDownloader()

                                # Get download config from config.yaml
                                downloads_config = config.__dict__.get("_downloads_config", None)
                                if downloads_config is None:
                                    config_file = os.path.join(detector_dir, "configs", "config.yaml")
                                    with open(config_file, "r") as f:
                                        yaml_config = yaml.safe_load(f)
                                    downloads_config = yaml_config.get("downloads", [])

                                # Find face detection model download config
                                face_model_downloaded = False
                                for download in downloads_config:
                                    if "face_detection_s3_path" in download:
                                        bucket = download.get("face_detection_bucket", download.get("bucket"))
                                        s3_path = download.get("face_detection_s3_path")
                                        local_path = download.get("face_detection_local_path", alt_model_path)

                                        # Make local_path absolute if relative
                                        if not os.path.isabs(local_path):
                                            local_path = os.path.join(detector_dir, local_path.lstrip("./"))

                                        detector_logger.info(
                                            f"Downloading face detection model from s3://{bucket}/{s3_path}"
                                        )
                                        downloader.download_file(bucket, s3_path, local_path)

                                        # Check if download was successful
                                        if os.path.exists(local_path):
                                            model_path = local_path
                                            face_model_downloaded = True
                                            detector_logger.info(
                                                f"Successfully downloaded face detection model to: {model_path}"
                                            )
                                            break

                                        return None

                            except Exception as e:
                                detector_logger.warning(f"Face detection model download failed: {e}")
                                if not os.path.exists(alt_model_path):
                                    detector_logger.warning(
                                        f"Face detection model file not found: {model_path} or {alt_model_path}. "
                                        "Face detection will not be available."
                                    )
                                    return None

                    # Load SCRFD detector
                    face_detector = SCRFD(model_file=model_path)
                    detector_logger.info(f"Face detection model loaded successfully: {model_path}")

                except Exception as e:
                    detector_logger.error(f"Failed to load face detection model: {str(e)}")
                    return None

    return face_detector


def load_model(torchscript_file: str = None, device: str = "cpu", categories_file: str = None):
    """
    Load TorchScript model for inference.

    Args:
        torchscript_file: Path to TorchScript model file (.pt) (uses config default if None)
        device: Device to use for inference - 'cpu' or 'cuda' (default: 'cpu')
        categories_file: Path to categories YAML file (uses config default if None)
    """
    global model_session, class_names

    # Double-checked locking pattern to avoid race conditions
    if model_session is None:
        with _model_lock:
            # Check again after acquiring lock (another thread might have loaded it)
            if model_session is None:
                try:
                    # Use config defaults if not provided
                    if torchscript_file is None:
                        # Get TorchScript model path from config
                        torchscript_file = config.model.torchscript_file

                    if categories_file is None:
                        categories_file = config.paths.categories_file

                    # Check if the model file exists
                    model_path = torchscript_file

                    # Try different paths for the model file
                    detector_dir = os.path.dirname(os.path.abspath(__file__))
                    if not os.path.exists(model_path):
                        # Try relative to detector directory
                        alt_model_path = os.path.join(detector_dir, model_path.lstrip("./"))
                        if os.path.exists(alt_model_path):
                            model_path = alt_model_path
                            detector_logger.info(f"Using model from detector directory: {model_path}")
                        else:
                            alt_model_path2 = os.path.join(detector_dir, "models/model.ts")
                            if os.path.exists(alt_model_path2):
                                model_path = alt_model_path2
                                detector_logger.info(f"Using model from: {model_path}")
                            else:
                                # Try to download the TorchScript model from S3
                                detector_logger.warning(
                                    f"TorchScript model file not found: {model_path}, {alt_model_path}, {alt_model_path2}"
                                )
                                detector_logger.info("Attempting to download TorchScript model from S3...")

                                try:
                                    from .download_model import S3ModelDownloader

                                    downloader = S3ModelDownloader()

                                    # Get download config from config.yaml
                                    config_file = os.path.join(detector_dir, "configs", "config.yaml")
                                    with open(config_file, "r") as f:
                                        yaml_config = yaml.safe_load(f)
                                    downloads_config = yaml_config.get("downloads", [])

                                    # Download TorchScript model - use TorchScript paths from config
                                    for download in downloads_config:
                                        bucket = download.get("bucket")
                                        ts_s3_path = download.get("torchscript_s3_path")
                                        ts_local_path = download.get("torchscript_local_path")

                                        # Skip if TorchScript paths not configured
                                        if not ts_s3_path or not ts_local_path:
                                            continue

                                        # Make local_path absolute if relative
                                        if not os.path.isabs(ts_local_path):
                                            ts_local_path = os.path.join(detector_dir, ts_local_path.lstrip("./"))

                                        detector_logger.info(
                                            f"Downloading TorchScript model from s3://{bucket}/{ts_s3_path}"
                                        )
                                        downloader.download_file(bucket, ts_s3_path, ts_local_path)

                                        # Check if download was successful
                                        if os.path.exists(ts_local_path):
                                            model_path = ts_local_path
                                            detector_logger.info(
                                                f"Successfully downloaded TorchScript model to: {model_path}"
                                            )
                                            break
                                    else:
                                        # If loop didn't break, download failed
                                        raise FileNotFoundError(
                                            f"Could not download TorchScript model from S3. "
                                            f"Please ensure TorchScript paths are configured in config.yaml "
                                            f"or place it at: {alt_model_path2}"
                                        )

                                except Exception as e:
                                    detector_logger.warning(f"TorchScript model download failed: {e}")
                                    raise FileNotFoundError(
                                        f"TorchScript model file not found and could not download from S3. "
                                    )

                    # Set PyTorch device
                    if device.lower() == "gpu" or device.lower() == "cuda":
                        if torch.cuda.is_available():
                            torch_device = torch.device("cuda")
                            detector_logger.info("Using GPU acceleration with CUDA")
                        else:
                            torch_device = torch.device("cpu")
                            detector_logger.info("GPU not available, falling back to CPU")
                    else:
                        torch_device = torch.device("cpu")
                        detector_logger.info("Using CPU execution")

                    # Load TorchScript model
                    detector_logger.info(f"Loading TorchScript model from: {model_path}")
                    model_session = torch.jit.load(model_path, map_location=torch_device)
                    model_session.eval()
                    model_session.to(torch_device)

                    detector_logger.info(f"TorchScript model loaded successfully on {torch_device}")

                    # Load class names
                    if os.path.exists(categories_file):
                        class_names = load_class_names(categories_file)
                        detector_logger.info(f"Loaded {len(class_names)} class names from {categories_file}")
                    else:
                        # Try relative to detector directory
                        detector_dir = os.path.dirname(os.path.abspath(__file__))
                        alt_categories_file = os.path.join(detector_dir, "configs/categories.yaml")
                        if os.path.exists(alt_categories_file):
                            class_names = load_class_names(alt_categories_file)
                            detector_logger.info(
                                f"Loaded {len(class_names)} class names from detector directory: {alt_categories_file}"
                            )
                        else:
                            detector_logger.warning(
                                f"Categories file not found: {categories_file} or {alt_categories_file}"
                            )
                            class_names = []

                except Exception as e:
                    raise RuntimeError(f"Failed to load TorchScript model: {str(e)}")


def detect(
    img_input: Union[str, bytes, None] = None,
    split_ratio: float = 0.5,
    conf_thres: float = 0.6,
    img_size: int = 640,
    device: str = "cpu",
    torchscript_file: str = None,
    categories_file: str = None,
    source_id_left: str = "left",
    source_id_right: str = "right",
    use_face_detection: bool = False,
    face_detection_handler=None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Detect two users in an image.

    Args:
        img_input: Single image input - can be str (path), bytes (image data), or None (default image)
        split_ratio: Split ratio for left/right (0.0 to 1.0). Default is 0.5 (50/50 split).
                     Ratio is the proportion of the left side.
        conf_thres: Confidence threshold for detections (default: 0.6)
        img_size: Input image size (default: 640)
        device: Device to use for inference - 'cpu' or 'gpu' (default: 'cpu')
        torchscript_file: Path to TorchScript model file (.pt) (uses config default if None)
        categories_file: Path to categories YAML file (uses config default if None)
        source_id_left: Unique identifier for the left side (default: "left")
        source_id_right: Unique identifier for the right side (default: "right")
        use_face_detection: If True, use face detection to dynamically determine split point (default: False)
        face_detection_handler: Face detection handler (e.g., SCRFD detector). Required if use_face_detection=True

    Returns:
        Tuple containing (left_result, right_result) - both are dictionaries containing detection results
        from processing the left and right parts of the split image

    Raises:
        FileNotFoundError: If image file is not found
        RuntimeError: If model loading or inference fails

    )
    """
    image_data = _read_image_data(img_input)

    # Convert bytes to PIL Image
    img = Image.open(io.BytesIO(image_data)).convert("RGB")

    img_array = np.array(img)

    use_static_from_config = config.postprocessing.preprocessing.frame_static_split

    if face_detection_handler is None and not use_static_from_config:
        face_detection_handler = load_face_detector(device=device)

    if use_face_detection and face_detection_handler is None:
        face_detection_handler = load_face_detector(device=device)

    if not use_static_from_config and face_detection_handler is not None:
        detector_logger.info("Using dynamic face-based splitting")
        config_split_ratio = config.postprocessing.preprocessing.split_ratio
        fallback_ratio = split_ratio if split_ratio != 0.5 else config_split_ratio
        left_array, right_array, actual_ratio = dynamic_split_by_faces(
            img_array, face_detection_handler, fallback_ratio=fallback_ratio
        )
        detector_logger.info(f"Dynamic split completed: ratio={actual_ratio:.3f}")
    else:
        # Use static split (from config or parameter)
        config_split_ratio = config.postprocessing.preprocessing.split_ratio
        final_split_ratio = split_ratio if split_ratio != 0.5 else config_split_ratio
        detector_logger.info(
            f"Splitting image with ratio {final_split_ratio} (left: {final_split_ratio*100:.1f}%, right: {(1-final_split_ratio)*100:.1f}%)"
        )
        left_array, right_array = static_split_image(img_array, ratio=final_split_ratio)

    detector_logger.debug(f"Split image: left shape {left_array.shape}, right shape {right_array.shape}")

    # Debug: Save split images for verification
    debug_save_split_images(left_array, right_array, img_input)

    # Convert numpy arrays back to bytes
    left_bytes = _numpy_to_bytes(left_array)
    right_bytes = _numpy_to_bytes(right_array)

    detector_logger.info("Processing left and right image parts sequentially...")

    # Load model first
    load_model(torchscript_file, device, categories_file)

    try:
        detector_logger.info(f"Processing {source_id_left} side...")
        left_result = process_side_image(
            right_bytes, img_size, conf_thres, device, torchscript_file, categories_file, source_id_left, zone="left"
        )
        total_detections_left = len(left_result["detections"])
        detector_logger.info(f"{source_id_left} side processed, found {total_detections_left} detections")

        detector_logger.info(f"Processing {source_id_right} side...")
        right_result = process_side_image(
            left_bytes, img_size, conf_thres, device, torchscript_file, categories_file, source_id_right, zone="right"
        )
        total_detections_right = len(right_result["detections"])
        detector_logger.info(f"{source_id_right} side processed, found {total_detections_right} detections")
    except Exception as e:
        detector_logger.error(f"Error processing image sides: {e}")
        raise

    detector_logger.info("Both image parts processed successfully")

    return create_inference_response(
        left=left_result,
        right=right_result,
    )
