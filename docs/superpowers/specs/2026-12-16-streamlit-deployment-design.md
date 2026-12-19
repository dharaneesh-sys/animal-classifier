# Streamlit Deployment — Design

**Intent:** Run the existing 25-class animal classifier (MobileNetV3-Large,
`checkpoints/best.pt` + FP32 `best.onnx`, v2 Mixup) as a Streamlit app on
localhost:8501, alongside the existing FastAPI dashboard (not replacing it).

**Chosen approach (user-approved 2026-12-16):** Localhost Streamlit.
Rejected: Streamlit Community Cloud (needs GitHub repo — project is not git
yet — plus ONNX-only slim deps and a committed 17 MB model) and Docker on
clutchd-1 (ops overhead unjustified for a local demo).

## What gets built

- `streamlit_app.py` (project root) — the whole UI + wiring:
  - `st.set_page_config`, title/header, sidebar with model status
    (`dashboard.predictor.get_status()`), supported classes list.
  - Input: `st.file_uploader` (jpg/jpeg/png/webp) **and** `st.camera_input`.
  - On submit: validate via existing `predictor.predict(bytes, top_k=5)`
    (inherits 10 MB limit, JPEG/PNG/WebP content check, ONNX-first inference,
    `ANIMAL_MODEL_PATH` override). Show uploaded image, top-1 label +
    confidence prominently, top-5 as `st.progress` bars + percentages.
  - Errors surfaced with `st.error` from `InvalidImageError` /
    `ModelNotTrainedError` — never fake predictions (matches dashboard rule).
  - Import path: run from project root (`streamlit run streamlit_app.py`
    with `.venv`), so `sys.path` includes root and `src/` via the editable
    install; fall back to inserting `src/` if `animal_classifier` import fails.
- `streamlit` added to a new `streamlit_requirements` extra in
  `pyproject.toml` (`streamlit>=1.37`) and/or `requirements-streamlit.txt`
  at root. Keep root `requirements.txt` (torch etc.) unchanged.
- `.streamlit/config.toml` — theme only if trivial; otherwise omit.
- `tests/test_streamlit_app.py` — headless tests using
  `streamlit.testing.v1.AppTest`: app runs without exception, uploader/table
  present, and (skipped if checkpoint/dataset absent) a real sample image
  from `data/animals/cat/` predicts a label in `CLASSES` with confidence in
  (0, 1]. AppTest upload: `at.get("file_uploader")[0].upload(...)` may not
  exist in older Streamlit; if unavailable, test the pure helper instead.

To make the app testable, factor UI-independent logic into small functions
in `streamlit_app.py` guarded by `if __name__ == "__main__": main()` is NOT
enough for Streamlit (it runs the script top-to-bottom) — instead structure
as: pure helpers (`predict_bytes(bytes) -> list[dict]`, wrapping predictor,
raising the predictor errors) + `main()` called unconditionally at module
level only when not imported under test... Simplest robust pattern used by
Streamlit: define `main()`, call it at the bottom unconditionally, and in
tests use `AppTest.from_file("streamlit_app.py").run()`. Helpers must be
importable without triggering Streamlit widgets: wrap widget code in
`main()` and call `main()` only under `__name__ == "__main__"` — under
`streamlit run`, `__name__ == "__main__"` is True, so this works for both.

## Non-goals

No training changes, no model re-export, no FastAPI dashboard changes, no
hosting/auth/HTTPS, no batch prediction.

## Constraints

- Python 3.12 `.venv` already has torch 2.15.0+cpu, onnxruntime 1.32.0.
- Model load must be cached (`st.cache_resource`) — the predictor already
  caches, so do not reload per rerun; keep the cache at the predictor layer.
- Reruns: only predict when a new file/camera capture differs from the
  previous one (store hash in `st.session_state`) to avoid recompute churn.

## Verification

1. Install streamlit into `.venv`; `ruff check streamlit_app.py tests/test_streamlit_app.py`.
2. `pytest -q` passes (new tests + existing smoke tests).
3. Headless run: `streamlit run streamlit_app.py --server.headless true
   --server.port 8501` in background, `curl -s localhost:8501` returns 200,
   then drive a prediction through AppTest with a real `data/animals/cat/*.jpg`
   and assert top-1 is a valid class.
4. README gains a short "Streamlit app" section with the run command.
