"""Streamlit app for the 25-class animal classifier.

Run from the project root:

    .venv/bin/streamlit run streamlit_app.py --server.port 8501

All inference goes through ``dashboard.predictor`` (the same code as the
FastAPI dashboard); this module only adds the Streamlit UI around it.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent

try:
    from animal_classifier.classes import CLASSES
except ImportError:  # running from a different cwd without an editable install
    _SRC_DIR = _PROJECT_ROOT / "src"
    if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
        sys.path.insert(0, str(_SRC_DIR))
    from animal_classifier.classes import CLASSES

import streamlit as st  # noqa: E402

from dashboard.predictor import (  # noqa: E402
    InvalidImageError,
    ModelNotTrainedError,
    get_status,
    predict,
)


def predict_bytes(
    image_bytes: bytes, top_k: int = 5
) -> list[dict[str, str | float]]:
    """Thin pass-through to ``dashboard.predictor.predict``.

    Predictor errors (``InvalidImageError``, ``ModelNotTrainedError``)
    propagate to the caller unchanged.
    """
    return predict(image_bytes, top_k=top_k)


def _render_sidebar() -> None:
    status: dict[str, Any] = get_status()
    st.sidebar.header("Model status")
    if status.get("model_loaded"):
        st.sidebar.success(str(status.get("message", "Model ready.")))
    else:
        st.sidebar.warning(str(status.get("message", "Model not available.")))
    if status.get("checkpoint"):
        st.sidebar.write(f"Checkpoint: `{status['checkpoint']}`")
    st.sidebar.write(f"Architecture: `{status.get('arch', 'unknown')}`")
    st.sidebar.write(f"Classes: {status.get('classes_count', len(CLASSES))}")
    st.sidebar.header("Supported classes")
    st.sidebar.write(", ".join(CLASSES))


def _input_bytes() -> bytes | None:
    upload_tab, camera_tab = st.tabs(["Upload a photo", "Take a photo"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Upload an animal photo",
            type=["jpg", "jpeg", "png", "webp"],
        )
    with camera_tab:
        camera_photo = st.camera_input("Take a photo with your camera")
    if uploaded is not None:
        return uploaded.getvalue()
    if camera_photo is not None:
        return camera_photo.getvalue()
    return None


def _run_prediction(image_bytes: bytes, byte_hash: str) -> None:
    """Predict once per distinct image; reuse session-state results on reruns."""
    if st.session_state.get("pred_hash") == byte_hash:
        return
    try:
        results: list[dict[str, str | float]] | None = predict_bytes(
            image_bytes, top_k=5
        )
        error: str | None = None
    except (InvalidImageError, ModelNotTrainedError) as exc:
        results, error = None, str(exc)
    except Exception as exc:  # catch-all: never traceback into the UI
        results, error = None, f"Prediction failed: {exc}"
    st.session_state["pred_hash"] = byte_hash
    st.session_state["pred_results"] = results
    st.session_state["pred_error"] = error


def _render_results(byte_hash: str) -> None:
    if st.session_state.get("pred_hash") != byte_hash:
        st.info("Click **Predict** to classify this photo.")
        return
    error = st.session_state.get("pred_error")
    if error:
        st.error(str(error))
        return
    results = st.session_state.get("pred_results") or []
    if not results:
        return
    top = results[0]
    top_confidence = float(top["confidence"])
    st.metric(
        label="Top prediction",
        value=str(top["label"]),
        delta=f"{top_confidence:.1%}",
    )
    st.subheader("Top 5 predictions")
    for result in results:
        confidence = float(result["confidence"])
        st.write(f"{result['label']} — {confidence:.1%}")
        st.progress(confidence)


def main() -> None:
    st.set_page_config(page_title="Animal Classifier", layout="centered")
    st.title("Animal Classifier")
    st.write(
        "Upload or capture a photo of one of the 25 supported animals "
        "and the model will classify it."
    )
    _render_sidebar()

    image_bytes = _input_bytes()
    if not image_bytes:
        st.info("Upload a photo or take one with your camera to get started.")
        return

    st.image(image_bytes, caption="Your photo")
    byte_hash = hashlib.sha256(image_bytes).hexdigest()
    if st.button("Predict", type="primary"):
        _run_prediction(image_bytes, byte_hash)

    _render_results(byte_hash)


if __name__ == "__main__":
    main()
