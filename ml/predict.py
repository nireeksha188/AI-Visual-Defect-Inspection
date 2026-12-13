"""Standalone PyTorch ResNet-18 inference helper for Screw Body / Screw Head checkpoints."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


def predict_image(model_path: Path, image_path: Path) -> dict:
    """Load a trained ResNet-18 .pth checkpoint and classify a single image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    class_to_idx = checkpoint.get("class_to_idx", {"NG": 0, "OK": 1})
    image_size = int(checkpoint.get("image_size", 224))
    mean = checkpoint.get("mean", [0.485, 0.456, 0.406])
    std = checkpoint.get("std", [0.229, 0.224, 0.225])

    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(class_to_idx))
    net.load_state_dict(checkpoint["model_state_dict"], strict=True)
    net.to(device)
    net.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    pil_image = Image.open(image_path).convert("RGB")
    tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(net(tensor), dim=1).squeeze(0).cpu().tolist()

    ng_idx = class_to_idx.get("NG", 0)
    ok_idx = class_to_idx.get("OK", 1)
    ng_prob = float(probs[ng_idx])
    ok_prob = float(probs[ok_idx])

    prediction = "NG" if ng_prob >= ok_prob else "OK"
    confidence = ng_prob if prediction == "NG" else ok_prob

    return {
        "image": str(image_path),
        "model": model_path.name,
        "prediction": prediction,
        "confidence": round(confidence, 4),
        "probabilities": {"NG": round(ng_prob, 4), "OK": round(ok_prob, 4)},
    }


def main():
    parser = argparse.ArgumentParser(description="Run ResNet-18 fastener defect prediction.")
    parser.add_argument("--model", required=True, type=Path, help="Path to body_model.pth or head_model.pth")
    parser.add_argument("--image", required=True, type=Path, help="Path to fastener image")
    args = parser.parse_args()

    result = predict_image(args.model, args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
