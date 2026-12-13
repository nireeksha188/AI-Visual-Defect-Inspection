import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2  # <-- NEW
import numpy as np  # <-- NEW
import torch
import torch.nn as nn
from torchvision import models, transforms

from app.config import MAX_IMAGES_PER_BATCH, MODEL_REGISTRY, normalize_inspection_type
from app.heatmap import generate_defect_heatmap  # <-- NEW
from app.services.preprocessing import PreprocessedImage, build_model_transform

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Single image inference output from a trained ResNet-18 checkpoint."""

    prediction: str  # "OK" or "NG"
    confidence: float  # Predicted class probability (0.0 - 1.0)
    defect_score: float  # Probability of "NG" class (0.0 - 1.0)
    inspection_type: str  # "Screw Body" or "Screw Head"
    model_file: str  # e.g. "body_model.pth" or "head_model.pth"
    is_mock: bool  # Always False for real checkpoint inference
    inference_time_ms: float
    heatmap_bytes: Optional[bytes] = None  # Raw PNG bytes when NG, else None
    defect_region: Optional[str] = None
    hotspot_coverage_pct: Optional[float] = None
    defect_label: Optional[str] = None
    defect_location: Optional[str] = None


@dataclass
class LoadedModelEntry:
    """Holds a loaded ResNet-18 model and its checkpoint preprocessing metadata."""

    inspection_type: str
    model_path: Path
    model: nn.Module
    transform: transforms.Compose
    idx_to_class: Dict[int, str]
    class_to_idx: Dict[str, int]
    image_size: int
    mean: List[float]
    std: List[float]
    lock: threading.Lock = field(default_factory=threading.Lock)


class MultiModelInspectionService:
    """Loads and serves trained PyTorch ResNet-18 models for Screw Body and Screw Head."""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models: Dict[str, LoadedModelEntry] = {}
        self.errors: Dict[str, str] = {}
        self.load_all_models()

    def _build_resnet18(self, num_classes: int) -> nn.Module:
        """Construct ResNet-18 backbone matching trained classifier head."""
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        return backbone

    def _load_single_checkpoint(
        self, inspection_type: str, model_path: Path
    ) -> LoadedModelEntry:
        """Load one .pth checkpoint and configure its transforms and class mapping."""
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Trained model weights not found for '{inspection_type}' at '{model_path}'."
            )

        try:
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=True
            )
        except Exception:
            checkpoint = torch.load(
                model_path, map_location=self.device, weights_only=False
            )

        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError(
                f"Checkpoint '{model_path.name}' must be a dict containing 'model_state_dict'."
            )

        raw_class_to_idx = checkpoint.get("class_to_idx") or {"NG": 0, "OK": 1}
        class_to_idx = {str(k).strip().upper(): int(v) for k, v in raw_class_to_idx.items()}
        idx_to_class = {idx: label for label, idx in class_to_idx.items()}

        image_size = int(checkpoint.get("image_size", 224))
        mean = [float(x) for x in checkpoint.get("mean", [0.485, 0.456, 0.406])]
        std = [float(x) for x in checkpoint.get("std", [0.229, 0.224, 0.225])]

        state_dict = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in checkpoint["model_state_dict"].items()
        }

        net = self._build_resnet18(num_classes=len(idx_to_class))
        net.load_state_dict(state_dict, strict=True)
        net.to(self.device)
        net.eval()

        transform = build_model_transform(image_size=image_size, mean=mean, std=std)

        return LoadedModelEntry(
            inspection_type=inspection_type,
            model_path=model_path,
            model=net,
            transform=transform,
            idx_to_class=idx_to_class,
            class_to_idx=class_to_idx,
            image_size=image_size,
            mean=mean,
            std=std,
        )

    def load_all_models(self) -> None:
        """Load both Screw Body and Screw Head ResNet-18 .pth models."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}
        self.errors = {}

        for inspection_type, path in MODEL_REGISTRY.items():
            try:
                entry = self._load_single_checkpoint(inspection_type, path)
                self.models[inspection_type] = entry
                logger.info(
                    "Loaded '%s' ResNet-18 weights from '%s' on %s (classes=%s, size=%d).",
                    inspection_type,
                    path.name,
                    self.device,
                    entry.class_to_idx,
                    entry.image_size,
                )
            except Exception as exc:
                self.errors[inspection_type] = str(exc)
                logger.exception(
                    "Failed to load '%s' model from '%s': %s",
                    inspection_type,
                    path,
                    exc,
                )

    def load_model(self) -> None:
        """Alias for reloading all registered models at runtime."""
        self.load_all_models()

    @property
    def loaded(self) -> bool:
        """True when all registered models are loaded."""
        return len(self.models) == len(MODEL_REGISTRY) and not self.errors

    @property
    def mode(self) -> str:
        """Return 'resnet18' when models are loaded, otherwise 'error'."""
        return "resnet18" if len(self.models) > 0 else "unavailable"

    def get_status(self) -> dict:
        """Return detailed status for both Screw Body and Screw Head ResNet-18 models."""
        models_info = {}
        for inspection_type, path in MODEL_REGISTRY.items():
            entry: Optional[LoadedModelEntry] = self.models.get(inspection_type)
            if entry is not None:
                models_info[inspection_type] = {
                    "loaded": True,
                    "model_file": entry.model_path.name,
                    "model_path": str(entry.model_path),
                    "image_size": entry.image_size,
                    "class_to_idx": entry.class_to_idx,
                }
            else:
                models_info[inspection_type] = {
                    "loaded": False,
                    "model_file": path.name,
                    "model_path": str(path),
                    "error": self.errors.get(inspection_type, "Not loaded"),
                }

        loaded_count = len(self.models)
        total_count = len(MODEL_REGISTRY)
        if loaded_count == total_count:
            message = (
                f"Both ResNet-18 models loaded ({', '.join(e.model_path.name for e in self.models.values())}) "
                f"on {self.device}."
            )
        elif loaded_count > 0:
            message = (
                f"Loaded {loaded_count}/{total_count} ResNet-18 models. "
                f"Errors: {self.errors}"
            )
        else:
            message = f"No ResNet-18 models loaded. Errors: {self.errors}"

        return {
            "loaded": self.loaded,
            "mode": self.mode,
            "model_path": ", ".join(str(p) for p in MODEL_REGISTRY.values()),
            "device": self.device,
            "class_names": ["NG", "OK"],
            "message": message,
            "max_images_per_batch": MAX_IMAGES_PER_BATCH,
            "models": models_info,
        }

    def predict(
        self, item: PreprocessedImage, inspection_type: str = "Screw Body"
    ) -> PredictionResult:
        """Run real PyTorch ResNet-18 inference for the requested inspection type."""
        canonical_type = normalize_inspection_type(inspection_type)
        entry = self.models.get(canonical_type)
        if entry is None:
            detail = self.errors.get(canonical_type, "Model is not loaded.")
            raise RuntimeError(
                f"ResNet-18 model for '{canonical_type}' is unavailable: {detail}"
            )

        start = time.perf_counter()
        tensor = entry.transform(item.pil_image).unsqueeze(0).to(self.device)

        ng_idx = entry.class_to_idx.get("NG", 0)
        ok_idx = entry.class_to_idx.get("OK", 1)

        # Serialize inference + Grad-CAM hooks per model entry for thread safety
        with entry.lock:
            with torch.no_grad():
                logits = entry.model(tensor)
                probs_tensor = torch.softmax(logits, dim=1).squeeze(0)
                probabilities = probs_tensor.cpu().tolist()

            ng_prob = float(probabilities[ng_idx])
            ok_prob = float(probabilities[ok_idx])

            if ng_prob >= ok_prob:
                prediction = "NG"
                confidence = ng_prob
            else:
                prediction = "OK"
                confidence = ok_prob

            heatmap_bytes: Optional[bytes] = None
            defect_region: Optional[str] = None
            hotspot_coverage_pct: Optional[float] = None
            defect_label: Optional[str] = None
            defect_location: Optional[str] = None
            if prediction == "NG":
                try:
                    rgb_array = np.array(item.pil_image.convert("RGB"))
                    original_bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
                    hm_result = generate_defect_heatmap(
                        model=entry.model,
                        input_tensor=tensor,
                        original_bgr_img=original_bgr,
                        target_class_idx=ng_idx,
                        inspection_type=(
                            "screw_head"
                            if canonical_type == "Screw Head"
                            else "screw_body"
                        ),
                    )
                    heatmap_bytes = hm_result.png_bytes
                    defect_region = hm_result.defect_region
                    hotspot_coverage_pct = hm_result.hotspot_coverage_pct
                    defect_label = hm_result.defect_label
                    defect_location = hm_result.defect_location
                except Exception as exc:
                    logger.warning("Failed to generate defect heatmap: %s", exc)

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return PredictionResult(
            prediction=prediction,
            confidence=round(confidence, 4),
            defect_score=round(ng_prob, 4),
            inspection_type=canonical_type,
            model_file=entry.model_path.name,
            is_mock=False,
            inference_time_ms=round(elapsed_ms, 2),
            heatmap_bytes=heatmap_bytes,
            defect_region=defect_region,
            hotspot_coverage_pct=hotspot_coverage_pct,
            defect_label=defect_label,
            defect_location=defect_location,
        )


model_service = MultiModelInspectionService()