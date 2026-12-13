"""Image validation, OpenCV/Pillow preprocessing, and upload storage service."""

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

from app.config import ALLOWED_EXTENSIONS, MAX_IMAGE_SIZE_MB, UPLOADS_DIR


class ImageValidationError(ValueError):
    """Raised when an uploaded file fails image format or decoding checks."""


@dataclass
class PreprocessedImage:
    """Container for validated image metadata, saved file info, and RGB Pillow image."""

    original_filename: str
    stored_filename: str
    image_url: str
    saved_path: Path
    width: int
    height: int
    pil_image: Image.Image


def build_model_transform(
    image_size: int = 224,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    """Create a torchvision transform matching the checkpoint's preprocessing config."""
    return transforms.Compose(
        [
            transforms.Resize((int(image_size), int(image_size))),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def validate_and_preprocess_image(
    file_bytes: bytes,
    original_filename: str,
    save_to_disk: bool = True,
) -> PreprocessedImage:
    """Validate raw image bytes using OpenCV, save to uploads/, and convert to RGB PIL."""
    if not file_bytes:
        raise ImageValidationError(f"File '{original_filename}' is empty.")

    max_bytes = MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise ImageValidationError(
            f"File '{original_filename}' exceeds {MAX_IMAGE_SIZE_MB} MB limit."
        )

    ext = Path(original_filename or "image.jpg").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ImageValidationError(
            f"Unsupported format '{ext}' for '{original_filename}'. Allowed: {allowed}"
        )

    # Decode with OpenCV to verify valid image bytes and extract dimensions
    np_buffer = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr_image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    if bgr_image is None or bgr_image.size == 0:
        raise ImageValidationError(
            f"Could not decode '{original_filename}' as a valid image."
        )

    height, width = bgr_image.shape[:2]
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)

    stored_filename = f"{uuid.uuid4().hex}{ext}"
    saved_path = UPLOADS_DIR / stored_filename
    if save_to_disk:
        saved_path.write_bytes(file_bytes)

    return PreprocessedImage(
        original_filename=original_filename or stored_filename,
        stored_filename=stored_filename,
        image_url=f"/uploads/{stored_filename}",
        saved_path=saved_path,
        width=int(width),
        height=int(height),
        pil_image=pil_image,
    )
