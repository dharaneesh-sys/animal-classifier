"""Dataset loading: validation, transforms, and stratified splits.

Two input layouts are supported:

A) Pre-split:  ``<root>/train/<class>/...``, ``<root>/val/...``, ``<root>/test/...``
B) Raw:        ``<root>/<class>/...`` (split 70/15/15 by this module, stratified,
               deterministic; no files are copied)

Only the 25 classes in ``classes.CLASSES`` are used; any other folders in the
source dataset (the original download had ~90) are ignored.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.datasets.folder import ImageFolder

from animal_classifier.classes import CLASS_TO_IDX, CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _count_images(class_dir: Path) -> int:
    if not class_dir.is_dir():
        return 0
    return sum(
        1
        for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def validate_dataset(root: str | Path) -> dict[str, object]:
    """Report per-class image counts for a dataset root.

    Works for both layouts: for a pre-split root the counts are aggregated
    over train/val/test; for a raw root they are the per-class folder counts.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    split_roots = [root / name for name in ("train", "val", "test")]
    bases = [split for split in split_roots if split.is_dir()] or [root]

    counts: dict[str, int] = {}
    extra: set[str] = set()
    for base in bases:
        for child in base.iterdir():
            if not child.is_dir():
                continue
            if child.name in CLASS_TO_IDX:
                counts[child.name] = counts.get(child.name, 0) + _count_images(child)
            else:
                extra.add(child.name)

    for name in CLASSES:
        counts.setdefault(name, 0)

    return {
        "root": str(root),
        "counts": counts,
        "missing": [name for name in CLASSES if counts[name] == 0],
        "extra_ignored": sorted(extra),
        "total_selected_images": sum(counts.values()),
    }


class FilteredImageFolder(ImageFolder):
    """ImageFolder restricted to CLASSES, with targets remapped to our indices."""

    def __init__(self, root: str | Path, transform=None) -> None:
        root_str = str(root)
        # ImageFolder scans subfolders itself; afterwards we filter to CLASSES.
        super().__init__(root_str, transform=transform)
        kept_samples: list[tuple[str, int]] = []
        for path, target in self.samples:
            class_name = self.classes[target]
            if class_name in CLASS_TO_IDX:
                kept_samples.append((path, CLASS_TO_IDX[class_name]))
        if not kept_samples:
            raise ValueError(
                f"No images for any of the 25 classes found under {root}. "
                f"Subfolders present: {sorted(p.name for p in Path(root).iterdir() if p.is_dir())[:10]}"
            )
        self.samples = kept_samples
        self.targets = [target for _, target in kept_samples]
        self.classes = list(CLASSES)


def build_transforms(img_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) with ImageNet normalization."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(img_size * 256 / 224)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def _stratified_split(
    dataset: FilteredImageFolder, seed: int
) -> tuple[Subset, Subset, Subset]:
    """Deterministic stratified 70/15/15 split (indices only, no copying)."""
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, target in enumerate(dataset.targets):
        by_class.setdefault(target, []).append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for indices in by_class.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n >= 3:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
        else:
            n_val = n_test = 0
        n_train = n - n_val - n_test
        train_idx.extend(shuffled[:n_train])
        val_idx.extend(shuffled[n_train : n_train + n_val])
        test_idx.extend(shuffled[n_train + n_val :])
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)


def _targets_of(dataset: Dataset) -> list[int]:
    """Targets list for a FilteredImageFolder or a Subset of one."""
    if isinstance(dataset, Subset):
        base_targets = _targets_of(dataset.dataset)  # type: ignore[arg-type]
        return [base_targets[i] for i in dataset.indices]
    return list(dataset.targets)  # type: ignore[attr-defined]


def compute_class_weights(dataset: Dataset) -> torch.Tensor:
    """Inverse-frequency class weights (mean-normalized) for CrossEntropyLoss."""
    counts = Counter(_targets_of(dataset))
    weights = torch.tensor(
        [1.0 / max(counts.get(idx, 0), 1) for idx in range(len(CLASSES))],
        dtype=torch.float32,
    )
    weights *= len(CLASSES) / weights.sum()
    return weights


def get_dataloaders(
    root: str | Path,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 2,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Build train/val/test DataLoaders for either supported layout.

    Returns dict with keys ``train``, ``val``, ``test`` and ``class_weights``
    (a Tensor). The loaders' datasets always use our 25-class target indices.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    train_transform, eval_transform = build_transforms(img_size)
    pin_memory = torch.cuda.is_available()

    train_dir = root / "train"
    if train_dir.is_dir():
        def make_loader(split_dir: Path, transform) -> DataLoader:
            ds = FilteredImageFolder(split_dir, transform=transform)
            return DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=transform is train_transform,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=num_workers > 0,
            )

        loaders = {
            "train": make_loader(train_dir, train_transform),
            "val": make_loader(root / "val", eval_transform),
            "test": make_loader(root / "test", eval_transform),
        }
        loaders["class_weights"] = compute_class_weights(loaders["train"].dataset)
        return loaders

    # Raw layout: one folder per class; deterministic stratified split.
    # Note: the single filtered folder carries the train transform for the
    # train subset; eval subsets get their own folder with the eval transform.
    train_folder = FilteredImageFolder(root, transform=train_transform)
    train_subset, val_idx, test_idx = _stratified_split(train_folder, seed)

    # Rebuild eval subsets on an eval-transform folder sharing sample order by
    # re-running the same split on an identically-ordered folder.
    eval_folder = FilteredImageFolder(root, transform=eval_transform)
    _, val_subset, test_subset = _stratified_split(eval_folder, seed)

    def loader(ds: Dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )

    return {
        "train": loader(train_subset, shuffle=True),
        "val": loader(val_subset, shuffle=False),
        "test": loader(test_subset, shuffle=False),
        "class_weights": compute_class_weights(train_subset),
    }


def load_image_rgb(path: str | Path) -> Image.Image:
    """Load an image file as RGB (used by predict/evaluate helpers)."""
    with Image.open(path) as image:
        return image.convert("RGB").copy()
