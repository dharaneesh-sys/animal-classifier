"""Tests for the Streamlit app: pure helper + headless AppTest run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from animal_classifier.classes import CLASSES  # noqa: E402

from dashboard.predictor import InvalidImageError  # noqa: E402

import streamlit_app  # noqa: E402

_CHECKPOINTS = [ROOT / "checkpoints" / "best.pt", ROOT / "checkpoints" / "best.onnx"]
_SAMPLES = sorted((ROOT / "data" / "animals" / "cat").glob("*.jpg"))


def test_predict_bytes_returns_topk_for_real_sample() -> None:
    if not any(path.is_file() for path in _CHECKPOINTS) or not _SAMPLES:
        pytest.skip("checkpoint or data/animals/cat sample image missing")
    results = streamlit_app.predict_bytes(_SAMPLES[0].read_bytes(), top_k=5)
    assert len(results) == 5
    assert all(result["label"] in CLASSES for result in results)
    confidences = [float(result["confidence"]) for result in results]
    assert all(0 < conf <= 1 for conf in confidences)
    assert confidences == sorted(confidences, reverse=True)


def test_predict_bytes_rejects_garbage() -> None:
    with pytest.raises(InvalidImageError):
        streamlit_app.predict_bytes(b"not an image")


def test_apptest_runs_clean() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=120)
    assert not at.exception
    assert at.title and "Animal Classifier" in at.title[0].value
