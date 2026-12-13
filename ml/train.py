"""PyTorch ResNet-18 training CLI for VisionQC defect classification (OK vs NG)."""

import argparse
import copy
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]


def build_transforms(
    image_size: int,
    mean: List[float] = IMAGENET_MEAN,
    std: List[float] = IMAGENET_STD,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Build train (augmented) and val transforms matching backend preprocessing."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, val_transform


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Create a ResNet-18 model with a 2-class linear classification head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float, List[int], List[int]]:
    """Run one training or validation epoch and return loss, accuracy, targets, preds."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0
    all_targets: List[int] = []
    all_preds: List[int] = []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            preds = outputs.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (preds == labels).sum().item()
            total += batch_size

            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, all_targets, all_preds


def print_confusion_matrix(
    targets: List[int],
    preds: List[int],
    class_to_idx: Dict[str, int],
) -> None:
    """Print a labeled 2x2 confusion matrix for the validation split."""
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    num_classes = len(idx_to_class)
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]

    for t, p in zip(targets, preds):
        matrix[t][p] += 1

    labels = [idx_to_class[i] for i in range(num_classes)]
    print("\nValidation Confusion Matrix (rows=Actual, cols=Predicted):")
    header = "          " + "  ".join(f"{lbl:>6}" for lbl in labels)
    print(header)
    for row_idx, row in enumerate(matrix):
        row_str = "  ".join(f"{val:>6}" for val in row)
        print(f"Actual {labels[row_idx]:<3} {row_str}")


def train(args: argparse.Namespace) -> None:
    """Train ResNet-18 on train/ and val/ folders and save the best checkpoint."""
    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train/' and 'val/' subdirectories inside '{args.data_dir}'."
        )

    train_tf, val_tf = build_transforms(args.image_size)
    train_ds = datasets.ImageFolder(root=str(train_dir), transform=train_tf)
    val_ds = datasets.ImageFolder(root=str(val_dir), transform=val_tf)

    class_to_idx = {k.strip().upper(): int(v) for k, v in train_ds.class_to_idx.items()}
    val_class_to_idx = {k.strip().upper(): int(v) for k, v in val_ds.class_to_idx.items()}
    if class_to_idx != val_class_to_idx:
        raise ValueError(
            f"Class mismatch between train {class_to_idx} and val {val_class_to_idx}."
        )
    if set(class_to_idx.keys()) != {"NG", "OK"}:
        raise ValueError(
            f"Expected 'NG' and 'OK' class folders, found: {list(class_to_idx.keys())}"
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_resnet18(
        num_classes=len(class_to_idx),
        pretrained=not args.no_pretrained,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(
        f"Training ResNet-18 on {device} | train={len(train_ds)} val={len(val_ds)} "
        f"| classes={class_to_idx} | image_size={args.image_size}"
    )

    best_val_acc = -1.0
    best_state_dict = None
    best_val_targets: List[int] = []
    best_val_preds: List[int] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc, val_targets, val_preds = run_epoch(
            model, val_loader, criterion, device, optimizer=None
        )

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            best_state_dict = copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )
            best_val_targets = val_targets
            best_val_preds = val_preds

        marker = " *" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:.2f}%{marker}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state_dict,
        "class_to_idx": class_to_idx,
        "image_size": args.image_size,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
    }
    torch.save(checkpoint, args.output)
    print(f"\nSaved best checkpoint (Val Acc: {best_val_acc * 100:.2f}%) -> {args.output}")
    print_confusion_matrix(best_val_targets, best_val_preds, class_to_idx)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch ResNet-18 defect inspection model for VisionQC."
    )
    parser.add_argument(
        "--data_dir",
        required=True,
        type=Path,
        help="Dataset directory containing train/ and val/ subdirectories (each with NG/ and OK/).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output .pth checkpoint path (e.g., backend/models/bolt_model.pth).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs (default: 15).")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=0.0003, help="Learning rate (default: 0.0003).")
    parser.add_argument("--image_size", type=int, default=224, help="Input square image size (default: 224).")
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Disable downloading ImageNet pretrained weights (for offline testing).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
