"""Smoke tests: no dataset download and no pretrained-weight download needed."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from animal_classifier import CLASSES, build_model  # noqa: E402
from animal_classifier.data import get_dataloaders, validate_dataset  # noqa: E402
from animal_classifier.model import freeze_backbone, unfreeze_backbone  # noqa: E402

EXPECTED = [
    "bear", "bee", "butterfly", "cat", "cow", "deer", "dog", "dolphin", "duck",
    "eagle", "elephant", "fox", "horse", "kangaroo", "koala", "lion", "owl",
    "panda", "penguin", "shark", "snake", "tiger", "turtle", "whale", "zebra",
]


def test_classes_are_the_expected_25() -> None:
    assert list(CLASSES) == EXPECTED
    assert len(set(CLASSES)) == 25
    assert list(CLASSES) == sorted(CLASSES)


def test_model_forward_and_freeze() -> None:
    model = build_model("mobilenet_v3_large", num_classes=25, pretrained=False)
    model.eval()
    output = model(torch.randn(2, 3, 64, 64))
    assert output.shape == (2, 25)

    freeze_backbone(model)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("classifier" in name for name in trainable)

    unfreeze_backbone(model)
    assert all(p.requires_grad for p in model.parameters())


def test_validate_dataset_reports_missing_and_extra(tmp_path: Path) -> None:
    (tmp_path / "bear").mkdir()
    (tmp_path / "bear" / "a.jpg").write_bytes(b"x")
    (tmp_path / "bear" / "b.png").write_bytes(b"x")
    (tmp_path / "antelope").mkdir()  # not selected -> ignored/extra
    (tmp_path / "antelope" / "c.jpg").write_bytes(b"x")

    report = validate_dataset(tmp_path)
    assert report["counts"]["bear"] == 2
    assert report["total_selected_images"] == 2
    assert "cat" in report["missing"]
    assert report["extra_ignored"] == ["antelope"]


def test_dataloaders_raw_layout(tmp_path: Path) -> None:
    from PIL import Image

    for class_name in ("bear", "cat", "antelope"):  # antelope must be ignored
        folder = tmp_path / class_name
        folder.mkdir()
        for i in range(6):
            Image.new("RGB", (40, 40), color=(i * 30, 100, 150)).save(
                folder / f"{class_name}_{i}.jpg"
            )

    loaders = get_dataloaders(tmp_path, batch_size=4, img_size=32, num_workers=0)
    train_images, train_targets = next(iter(loaders["train"]))
    assert train_images.shape[1:] == (3, 32, 32)
    assert set(train_targets.tolist()) <= {EXPECTED.index("bear"), EXPECTED.index("cat")}
    # 12 selected images -> 8 train / 2 val / 2 test (per-class 4/1/1)
    assert len(loaders["train"].dataset) == 8
    assert len(loaders["val"].dataset) == 2
    assert len(loaders["test"].dataset) == 2
