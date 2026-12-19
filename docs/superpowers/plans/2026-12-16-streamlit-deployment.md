# Streamlit Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local Streamlit app (localhost:8501) classifying uploaded/camera animal photos with the existing predictor.

**Architecture:** Single `streamlit_app.py` at project root; pure helper `predict_bytes()` wraps `dashboard.predictor.predict()`; all widgets in `main()` guarded by `__name__ == "__main__"` so helpers stay importable. Model caching stays in the predictor layer.

**Tech Stack:** Streamlit >=1.37, existing torch/onnxruntime predictor, Pillow, pytest + `streamlit.testing.v1.AppTest`.

**Spec:** `docs/superpowers/specs/2026-12-16-streamlit-deployment-design.md`

## Global Constraints

- Reuse `dashboard.predictor.predict(bytes, top_k=5)`, `get_status()`, `InvalidImageError`, `ModelNotTrainedError` — no new inference code.
- Never show fake predictions when the model is missing; show `st.error`.
- 25 classes from `animal_classifier.classes.CLASSES` (fallback tuple in predictor already exists).
- FastAPI dashboard untouched. No committing (project is not a git repo).

## Review Focus

- Empty/corrupt/non-image upload → friendly `st.error`, no traceback.
- Missing checkpoint → status warning + error on predict, app still loads.
- Oversized (>10 MB) or GIF/BMP file → predictor's message shown verbatim.
- Streamlit rerun on unrelated widget interaction → no recompute (session-state hash of last predicted bytes).
- Running from a different cwd → `src/` fallback on sys.path keeps imports working.

---

### Task 1: Streamlit app + deps + tests

**Files:**
- Create: `streamlit_app.py`
- Create: `tests/test_streamlit_app.py`
- Modify: `pyproject.toml` (add `streamlit` optional-dependency group `streamlit = ["streamlit>=1.37"]`)
- Modify: `README.md` (add "Streamlit app" section after "Web dashboard")

**Interfaces:**
- Consumes: `dashboard.predictor.predict(image_bytes: bytes, top_k: int = 5) -> list[dict[str, str|float]]`, `get_status() -> dict`, `InvalidImageError`, `ModelNotTrainedError`; `CLASSES` from `animal_classifier.classes`.
- Produces: `predict_bytes(image_bytes: bytes, top_k: int = 5) -> list[dict[str, str|float]]` (thin pass-through that lets predictor errors propagate), `main() -> None`.

- [ ] **Step 1: Write failing tests** in `tests/test_streamlit_app.py`:
  - `test_predict_bytes_returns_topk_for_real_sample` — skip unless `checkpoints/best.pt` (or `best.onnx`) and a `data/animals/cat/*.jpg` exist; assert 5 results, labels in CLASSES, top confidence in (0,1], sorted descending.
  - `test_predict_bytes_rejects_garbage` — `predict_bytes(b"not an image")` raises `InvalidImageError`.
  - `test_apptest_runs_clean` — `AppTest.from_file("streamlit_app.py").run(timeout=120)`, assert no `exception` elements. Skip if checkpoint missing (app must still run; status shows warning — assert title/markdown present instead of requiring model).
- [ ] **Step 2: Run tests, confirm fail** (`ModuleNotFoundError: streamlit_app` / app missing):
  Run: `.venv/bin/python -m pytest tests/test_streamlit_app.py -q`
- [ ] **Step 3: Implement `streamlit_app.py`** — page config, sidebar status + class list, tabs or stacked sections for upload and camera, `st.image` preview, Predict button (or auto-predict on new bytes; prefer explicit button), top-1 metric, top-5 `st.progress(conf)` + `f"{label} — {conf:.1%}"`, error boxes for the two predictor errors plus a catch-all. Session-state byte-hash to skip recompute. sys.path fallback inserting `src/`.
- [ ] **Step 4: Add deps + README section** — `streamlit>=1.37` extra in pyproject; README section with `.venv/bin/pip install ".[streamlit]"` (or `pip install streamlit`) and `.venv/bin/streamlit run streamlit_app.py --server.port 8501`.
- [ ] **Step 5: Install + verify**
  Run: `.venv/bin/pip install "streamlit>=1.37"` then `.venv/bin/python -m pytest -q` (all pass), `.venv/bin/ruff check streamlit_app.py tests/test_streamlit_app.py` (clean; ruff may need `pip install ruff` — only if already available in venv, else skip and note it).
- [ ] **Step 6: Live smoke** — start headless server on 8501 in background, `curl -s -o /dev/null -w '%{http_code}' http://localhost:8501` → 200; kill server. Prediction correctness is covered by AppTest/pytest in Step 5.
