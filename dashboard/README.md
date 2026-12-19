# Animal Classifier Dashboard

A small web UI for the animal classifier: upload an animal photo and see the
model's top-5 predicted labels with confidence bars. It runs entirely on
localhost with no external assets (no CDN, frameworks, or web fonts), so it
works offline.

## Run it

From the **project root** (`animal-classifier/`):

```bash
pip install -r requirements.txt -r dashboard/requirements.txt
pip install -e .
uvicorn dashboard.app:app --reload --port 8000
```

`requirements.txt` at the root provides `torch` / `torchvision`;
`dashboard/requirements.txt` adds the serving layer (`fastapi`, `uvicorn`,
`python-multipart`, `Pillow`). The editable install (`pip install -e .`) makes
the `src/` layout importable as `animal_classifier`.

Then open <http://localhost:8000>.

Alternatives, also from the project root:

```bash
python -m dashboard.app
python dashboard/app.py
```

Both start the same server on <http://127.0.0.1:8000> without reload.

## Configuration

- `ANIMAL_MODEL_PATH` — path to the checkpoint. Defaults to
  `checkpoints/best.pt` in the project root. Example:

  ```bash
  ANIMAL_MODEL_PATH=/path/to/best.pt uvicorn dashboard.app:app --port 8000
  ```

## Before the model is trained

The dashboard starts fine with no checkpoint (and even if `torch` is not
installed yet):

- The status pill in the header shows amber **"Model not trained yet"**
  (it polls `GET /api/status`).
- Predicting returns HTTP 503 explaining that the model must be trained
  first — see the project README. No fake/demo predictions are ever shown.
- Once a checkpoint exists at `checkpoints/best.pt` (or at
  `ANIMAL_MODEL_PATH`), the pill turns green **"Model ready"** and
  predictions work. The checkpoint is loaded lazily on the first prediction
  and cached after that.

## Uploads

- Formats: JPEG, PNG, WebP (detected by file content via Pillow, not by
  filename extension).
- Maximum size: 10 MB, enforced on the server (HTTP 413 above that).
- Invalid or corrupt images return HTTP 400 with an explanation.

## Endpoints

| Route | Description |
|---|---|
| `GET /` | The dashboard page |
| `GET /api/status` | `{model_loaded, checkpoint, arch, classes_count, message}` |
| `POST /api/predict` | Multipart upload (field `image`) → `{label, confidence, predictions}` (top 5) |
