"""Predict animal labels for one image or a folder of images.

Example:
    python -m animal_classifier.predict path/to/photo.jpg --checkpoint checkpoints/best.pt
    python -m animal_classifier.predict folder/of/photos --topk 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

from animal_classifier.classes import CLASSES
from animal_classifier.data import IMAGENET_MEAN, IMAGENET_STD, load_image_rgb
from animal_classifier.model import build_model


def build_eval_transform(img_size: int = 224) -> transforms.Compose:
    """Preprocessing matching training evaluation (Resize -> CenterCrop)."""
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, list[str], int]:
    """Load (model, classes, img_size) from a training checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            f"{checkpoint_path} is not a training checkpoint "
            "(expected a dict with a 'state_dict' key; re-run training)."
        )
    classes = list(checkpoint.get("classes") or CLASSES)
    arch = str(checkpoint.get("arch") or "mobilenet_v3_large")
    img_size = int(checkpoint.get("img_size") or 224)
    model = build_model(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, classes, img_size


def predict_image(
    image_path: str | Path,
    model: nn.Module,
    classes: list[str],
    img_size: int = 224,
    topk: int = 5,
    device: torch.device | None = None,
    tta: bool = False,
) -> list[tuple[str, float]]:
    """Return top-k (label, confidence) predictions for one image file.

    With ``tta=True``, predictions are averaged over the image and its
    horizontal flip (test-time augmentation): usually a small accuracy gain
    at ~2x inference cost.
    """
    device = device or next(model.parameters()).device
    transform = build_eval_transform(img_size)
    tensor = transform(load_image_rgb(image_path)).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        if tta:
            flipped = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)[0]
            probabilities = (probabilities + flipped) / 2.0
    values, indices = torch.topk(probabilities, k=min(topk, len(classes)))
    return [
        (classes[int(index)], float(value))
        for value, index in zip(values.tolist(), indices.tolist(), strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Image file(s) or folder(s) of images.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--tta", action="store_true", help="Average predictions over the image and its horizontal flip.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, img_size = load_checkpoint(args.checkpoint, device)

    image_files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            image_files.extend(
                sorted(
                    p for p in path.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                )
            )
        elif path.is_file():
            image_files.append(path)
        else:
            raise FileNotFoundError(f"No such file or folder: {path}")

    for image_path in image_files:
        predictions = predict_image(
            image_path, model, classes, img_size, args.topk, device, tta=args.tta
        )
        rendered = ", ".join(f"{label} {conf:.1%}" for label, conf in predictions)
        print(f"{image_path}: {rendered}")


if __name__ == "__main__":
    main()
