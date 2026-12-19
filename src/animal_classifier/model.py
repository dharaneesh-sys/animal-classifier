"""Model factory: ImageNet-pretrained backbone + 25-class head.

Default architecture is MobileNetV3-Large (fast on CPU, good accuracy);
EfficientNet-B0 and ResNet50 are supported via the ``arch`` argument.
"""

from __future__ import annotations

import torch
from torch import nn

SUPPORTED_ARCHS = ("mobilenet_v3_large", "efficientnet_b0", "resnet50")


def build_model(
    arch: str = "mobilenet_v3_large",
    num_classes: int = 25,
    pretrained: bool = True,
) -> nn.Module:
    """Build a pretrained model with its classifier head resized to num_classes.

    Pretrained weights must be loaded BEFORE replacing the head: the factory
    functions overwrite ``num_classes`` with the ImageNet value (1000) when
    weights are given, so we load first and swap the final Linear afterwards.
    """
    from torchvision import models

    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(
            f"Unknown arch {arch!r}. Supported: {', '.join(SUPPORTED_ARCHS)}"
        )
    return model


def _head_parameters(model: nn.Module) -> list[torch.Tensor]:
    """Parameters of the classifier head (the part trained in phase 1)."""
    if hasattr(model, "classifier"):  # MobileNetV3 / EfficientNet
        return list(model.classifier.parameters())
    if hasattr(model, "fc"):  # ResNet
        return list(model.fc.parameters())
    raise TypeError(f"Cannot find classifier head on {type(model).__name__}")


def freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the classifier head."""
    head_params = {id(p) for p in _head_parameters(model)}
    for param in model.parameters():
        param.requires_grad = id(param) in head_params


def unfreeze_backbone(model: nn.Module) -> None:
    """Make every parameter trainable again."""
    for param in model.parameters():
        param.requires_grad = True


def set_bn_eval(model: nn.Module) -> None:
    """Set all BatchNorm modules to eval mode (used while backbone is frozen,
    so frozen BN running stats don't drift on the new dataset)."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def backbone_and_head_parameters(
    model: nn.Module,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split parameters into (backbone, head) for per-group learning rates."""
    head = _head_parameters(model)
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids and p.requires_grad]
    head = [p for p in head if p.requires_grad]
    return backbone, head


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
