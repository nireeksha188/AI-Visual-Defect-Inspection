"""Application configuration, filesystem paths, and dual-model registry."""

import os
from pathlib import Path

# Resolve backend root directory regardless of working directory
BACKEND_DIR = Path(__file__).resolve().parents[1]
APP_DIR = BACKEND_DIR / "app"
UPLOADS_DIR = BACKEND_DIR / "uploads"
MODELS_DIR = BACKEND_DIR / "models"
DB_PATH = BACKEND_DIR / "inspection.db"

# Dual ResNet-18 model registry for fastener inspection
INSPECTION_TYPE_BODY = "Screw Body"
INSPECTION_TYPE_HEAD = "Screw Head"

MODEL_REGISTRY = {
    INSPECTION_TYPE_BODY: Path(
        os.getenv("BODY_MODEL_PATH", str(MODELS_DIR / "body_model.pth"))
    ),
    INSPECTION_TYPE_HEAD: Path(
        os.getenv("HEAD_MODEL_PATH", str(MODELS_DIR / "head_model.pth"))
    ),
}

INSPECTION_TYPE_ALIASES = {
    "screw body": INSPECTION_TYPE_BODY,
    "screw_body": INSPECTION_TYPE_BODY,
    "body": INSPECTION_TYPE_BODY,
    "body_model": INSPECTION_TYPE_BODY,
    "screw head": INSPECTION_TYPE_HEAD,
    "screw_head": INSPECTION_TYPE_HEAD,
    "head": INSPECTION_TYPE_HEAD,
    "head_model": INSPECTION_TYPE_HEAD,
}

DEFAULT_INSPECTION_TYPE = INSPECTION_TYPE_BODY

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_IMAGE_SIZE_MB = 15
MAX_IMAGES_PER_BATCH: int = int(os.getenv("MAX_IMAGES_PER_BATCH", "100"))

# Ensure runtime directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def normalize_inspection_type(raw_type: str | None) -> str:
    """Normalize user/API inspection type string to canonical 'Screw Body' or 'Screw Head'."""
    if not raw_type or not raw_type.strip():
        return DEFAULT_INSPECTION_TYPE
    key = raw_type.strip().lower()
    if key in INSPECTION_TYPE_ALIASES:
        return INSPECTION_TYPE_ALIASES[key]
    raise ValueError(
        f"Unsupported inspection_type '{raw_type}'. "
        f"Must be '{INSPECTION_TYPE_BODY}' or '{INSPECTION_TYPE_HEAD}'."
    )
