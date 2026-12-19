"""FastAPI dashboard for the animal classifier.

Serves a single-page UI (dashboard/static/) and two JSON endpoints:
``GET /api/status`` and ``POST /api/predict``. The app imports and starts
even when torch or a trained checkpoint is unavailable; the predictor is
loaded lazily and ``/api/status`` reports why it is unavailable.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:  # uvicorn dashboard.app:app / python -m dashboard.app
    from .predictor import InvalidImageError, ModelNotTrainedError, get_status, predict
except ImportError:  # python dashboard/app.py (script dir on sys.path)
    from predictor import InvalidImageError, ModelNotTrainedError, get_status, predict

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
_CHUNK_SIZE = 1024 * 1024

app = FastAPI(title="Animal Classifier Dashboard")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/api/status")
async def status() -> dict[str, object]:
    try:
        return get_status()
    except Exception:
        logger.exception("Failed to determine model status")
        return {
            "model_loaded": False,
            "checkpoint": None,
            "arch": "mobilenet_v3_large",
            "classes_count": 0,
            "message": "Model status unavailable. See the server logs for details.",
        }


@app.post("/api/predict")
async def predict_image(image: UploadFile = File(...)) -> JSONResponse:
    data = bytearray()
    while True:
        chunk = await image.read(_CHUNK_SIZE)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image is too large. Maximum upload size is 10 MB.",
            )

    if not data:
        raise HTTPException(status_code=400, detail="No image data received.")

    try:
        predictions = predict(bytes(data), top_k=5)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotTrainedError as exc:
        detail = str(exc)
        if "README" not in detail:
            detail = (
                f"{detail} Train the model first (see the project README.md), "
                "then restart the dashboard."
            )
        raise HTTPException(status_code=503, detail=detail) from exc
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try again or check the server logs.",
        ) from None

    if not predictions:
        raise HTTPException(status_code=503, detail="The model returned no predictions.")
    top = predictions[0]
    return JSONResponse(
        {
            "label": top["label"],
            "confidence": float(top["confidence"]),
            "predictions": [
                {"label": str(p["label"]), "confidence": float(p["confidence"])}
                for p in predictions
            ],
        }
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=8000)
