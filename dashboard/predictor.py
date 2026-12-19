"""Lazy inference wrapper for the animal classifier dashboard.

The checkpoint is loaded once, on first use, and cached at module level.
Nothing in this module imports torch or ``animal_classifier`` at module
top level, so importing it (and therefore the FastAPI app) succeeds even
when torch is not installed or no checkpoint exists yet.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_ARCH = "mobilenet_v3_large"
DEFAULT_IMG_SIZE = 224
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PredictorError(Exception):
    """Base class for predictor errors."""


class ModelNotTrainedError(PredictorError):
    """Raised when no usable trained checkpoint is available."""


class InvalidImageError(PredictorError):
    """Raised when the uploaded bytes are not a supported, valid image."""


# (model, classes, arch, img_size, transform) once loaded.
_cache: dict[str, Any] | None = None
_cache_lock = threading.Lock()
_meta_cache: dict[str, Any] | None = None


def get_checkpoint_path() -> Path:
    """Resolve the checkpoint path from ANIMAL_MODEL_PATH or the default."""
    override = os.environ.get("ANIMAL_MODEL_PATH", "").strip()
    if override:
        return Path(override).expanduser()
    return _PROJECT_ROOT / "checkpoints" / "best.pt"


def _default_classes() -> tuple[str, ...]:
    try:
        from animal_classifier.classes import CLASSES

        return tuple(CLASSES)
    except Exception:  # package not built/installed yet
        logger.debug("animal_classifier.classes unavailable; using fallback", exc_info=True)
        return (
            "bear", "bee", "butterfly", "cat", "cow", "deer", "dog", "dolphin",
            "duck", "eagle", "elephant", "fox", "horse", "kangaroo", "koala",
            # (order must match animal_classifier.classes.CLASSES exactly)
            "lion", "owl", "panda", "penguin", "shark", "snake", "tiger",
            "turtle", "whale", "zebra",
        )


def _load_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ModelNotTrainedError(
            "PyTorch is not installed. Install the project dependencies "
            "(see the root requirements.txt / README.md), then restart the dashboard."
        ) from exc
    return torch


def _torch_load(path: Path) -> Any:
    torch = _load_torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older torch without the weights_only argument.
        return torch.load(path, map_location="cpu")


def _parse_checkpoint(checkpoint: Any) -> tuple[dict[str, Any], tuple[str, ...], str, int]:
    """Return (state_dict, classes, arch, img_size) from a checkpoint object."""
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        classes = tuple(checkpoint.get("classes") or _default_classes())
        arch = str(checkpoint.get("arch") or DEFAULT_ARCH)
        try:
            img_size = int(checkpoint.get("img_size") or DEFAULT_IMG_SIZE)
        except (TypeError, ValueError):
            img_size = DEFAULT_IMG_SIZE
        return state_dict, classes, arch, img_size
    if isinstance(checkpoint, dict):
        # Plain state_dict checkpoint.
        return checkpoint, _default_classes(), DEFAULT_ARCH, DEFAULT_IMG_SIZE
    raise ModelNotTrainedError(
        f"Checkpoint {get_checkpoint_path()} has an unexpected format; "
        "re-train the model or check ANIMAL_MODEL_PATH."
    )


def _peek_metadata(path: Path) -> tuple[str, int]:
    """Best-effort (arch, classes_count) from a checkpoint, without building a model."""
    global _meta_cache
    if _meta_cache is not None:
        return str(_meta_cache["arch"]), int(_meta_cache["classes_count"])
    checkpoint = _torch_load(path)
    _, classes, arch, _ = _parse_checkpoint(checkpoint)
    _meta_cache = {"arch": arch, "classes_count": len(classes)}
    return arch, len(classes)


def _onnx_candidates() -> list[Path]:
    """ONNX model paths in preference order.

    FP32 first: measured on the test split, INT8 dynamic quantization of
    MobileNetV3 drops accuracy to ~57% and is slower, so best_int8.onnx is
    deliberately NOT a candidate (the PyTorch FP32 path is the fallback).
    """
    candidates: list[Path] = []
    override = os.environ.get("ANIMAL_ONNX", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(_PROJECT_ROOT / "checkpoints" / "best.onnx")
    return candidates


_onnx_cache: dict[str, Any] | None = None


def _get_onnx_session() -> dict[str, Any] | None:
    """Load the ONNX session once, or return None when unavailable."""
    global _onnx_cache
    if _onnx_cache is not None:
        return _onnx_cache
    path = next((p for p in _onnx_candidates() if p.is_file()), None)
    if path is None:
        return None
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
    except Exception:
        logger.warning("ONNX runtime unavailable; falling back to PyTorch", exc_info=True)
        return None
    classes: tuple[str, ...] = _default_classes()
    classes_file = path.parent / "classes.json"
    if classes_file.is_file():
        try:
            import json

            parsed = json.loads(classes_file.read_text())
            if isinstance(parsed, list) and parsed:
                classes = tuple(str(name) for name in parsed)
        except Exception:
            logger.warning("Could not read %s; using default classes", classes_file, exc_info=True)
    _onnx_cache = {"session": session, "classes": classes, "path": path}
    logger.info("Loaded ONNX model from %s (%d classes)", path, len(classes))
    return _onnx_cache


def _predict_onnx(image: Any, top_k: int) -> list[dict[str, float | str]] | None:
    """Top-k predictions via ONNX Runtime, or None to use the PyTorch path."""
    onnx_state = _get_onnx_session()
    if onnx_state is None:
        return None
    try:
        _load_torch()  # raises ModelNotTrainedError when torch is unavailable
        from torchvision import transforms

        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(DEFAULT_IMG_SIZE),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        tensor = transform(image).unsqueeze(0).numpy()
        logits = onnx_state["session"].run(None, {"image": tensor})[0][0]
        logits = logits - logits.max()
        probabilities = np.exp(logits) / np.exp(logits).sum()
    except ModelNotTrainedError:
        raise
    except Exception:
        logger.warning("ONNX inference failed; falling back to PyTorch", exc_info=True)
        return None
    classes: tuple[str, ...] = onnx_state["classes"]
    top_count = min(top_k, len(probabilities), len(classes))
    indices = probabilities.argsort()[::-1][:top_count]
    return [
        {"label": str(classes[int(i)]), "confidence": float(probabilities[int(i)])}
        for i in indices
    ]


def get_status() -> dict[str, Any]:
    """Report model availability without crashing when nothing is trained."""
    path = get_checkpoint_path()
    if _cache is not None:
        return {
            "model_loaded": True,
            "checkpoint": str(path),
            "arch": str(_cache["arch"]),
            "classes_count": int(len(_cache["classes"])),
            "message": "Model loaded and ready to predict.",
        }
    if not path.is_file():
        onnx_path = next((p for p in _onnx_candidates() if p.is_file()), None)
        if onnx_path is not None:
            return {
                "model_loaded": True,
                "checkpoint": str(onnx_path),
                "arch": DEFAULT_ARCH,
                "classes_count": int(len(_default_classes())),
                "message": f"ONNX model loaded from {onnx_path} (fast CPU inference).",
            }
        return {
            "model_loaded": False,
            "checkpoint": None,
            "arch": DEFAULT_ARCH,
            "classes_count": int(len(_default_classes())),
            "message": (
                f"No trained checkpoint found at {path}. "
                "Train the model first (see README.md), then restart the dashboard."
            ),
        }
    # Checkpoint exists: report ready if torch can read it.
    try:
        arch, classes_count = _peek_metadata(path)
    except ModelNotTrainedError as exc:
        return {
            "model_loaded": False,
            "checkpoint": str(path),
            "arch": DEFAULT_ARCH,
            "classes_count": int(len(_default_classes())),
            "message": str(exc),
        }
    except Exception as exc:  # unreadable/corrupt checkpoint
        logger.exception("Failed to read checkpoint metadata from %s", path)
        return {
            "model_loaded": False,
            "checkpoint": str(path),
            "arch": DEFAULT_ARCH,
            "classes_count": int(len(_default_classes())),
            "message": f"Checkpoint found at {path} but could not be read: {exc}",
        }
    return {
        "model_loaded": True,
        "checkpoint": str(path),
        "arch": arch,
        "classes_count": classes_count,
        "message": "Trained checkpoint found; the model will load on the first prediction.",
    }


def _get_predictor() -> dict[str, Any]:
    global _cache
    if _cache is not None:
        return _cache
    with _cache_lock:
        if _cache is not None:
            return _cache
        path = get_checkpoint_path()
        if not path.is_file():
            raise ModelNotTrainedError(
                f"No trained checkpoint found at {path}. "
                "Train the model first (see README.md), then try again."
            )
        torch = _load_torch()
        try:
            from animal_classifier.model import build_model
        except ImportError as exc:
            raise ModelNotTrainedError(
                "The animal_classifier package is not available. "
                "Install the project in editable mode (pip install -e .) "
                "and restart the dashboard."
            ) from exc

        logger.info("Loading checkpoint from %s", path)
        checkpoint = _torch_load(path)
        state_dict, classes, arch, img_size = _parse_checkpoint(checkpoint)

        model = build_model(arch, num_classes=len(classes), pretrained=False)
        model.load_state_dict(state_dict)
        model.eval()

        from torchvision import transforms

        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
        _cache = {
            "model": model,
            "classes": classes,
            "arch": arch,
            "img_size": img_size,
            "transform": transform,
            "torch": torch,
        }
        logger.info("Loaded %s with %d classes (img_size=%d)", arch, len(classes), img_size)
        return _cache


def validate_image(image_bytes: bytes) -> Any:
    """Validate uploaded bytes with PIL and return an RGB PIL Image."""
    if not image_bytes:
        raise InvalidImageError("The uploaded file is empty.")
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise InvalidImageError(
            "Pillow is not installed; cannot read the uploaded image."
        ) from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            fmt = (probe.format or "").upper()
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "That file is not a valid image. Upload a JPEG, PNG, or WebP photo."
        ) from exc

    if fmt not in ALLOWED_FORMATS:
        raise InvalidImageError(
            f"Unsupported image format '{fmt or 'unknown'}'. "
            "Upload a JPEG, PNG, or WebP photo."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            return image.convert("RGB").copy()
    except (OSError, ValueError) as exc:
        raise InvalidImageError(
            "The image could not be read. Upload a valid JPEG, PNG, or WebP photo."
        ) from exc


def predict(image_bytes: bytes, top_k: int = 5) -> list[dict[str, float | str]]:
    """Return the top-k predictions as [{label, confidence}], sorted desc."""
    image = validate_image(image_bytes)
    # Fast path: FP32 ONNX when available (INT8 measured much worse here).
    onnx_predictions = _predict_onnx(image, top_k)
    if onnx_predictions is not None:
        return onnx_predictions
    predictor = _get_predictor()
    torch = predictor["torch"]
    model = predictor["model"]
    classes: tuple[str, ...] = predictor["classes"]
    transform = predictor["transform"]
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        top_count = min(top_k, probabilities.shape[0], len(classes))
        values, indices = torch.topk(probabilities, k=top_count)

    return [
        {"label": str(classes[int(index)]), "confidence": float(value)}
        for value, index in zip(values.tolist(), indices.tolist(), strict=True)
    ]
