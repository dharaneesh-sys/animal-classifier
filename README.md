# Animal Classifier

Deep-learning model (PyTorch, MobileNetV3 transfer learning) that classifies a
photo into one of **25 famous animals**: bear, bee, butterfly, cat, cow, deer,
dog, dolphin, duck, eagle, elephant, fox, horse, kangaroo, koala, lion, owl,
panda, penguin, shark, snake, tiger, turtle, whale, zebra.

See `PLAN.md` for the full plan, approach comparison, and honest limits.

## Setup (already done on this machine)

A Python 3.12 venv with torch (CPU) lives in `.venv/`. To recreate elsewhere:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e .          # core package
uv pip install --python .venv/bin/python -r dashboard/requirements.txt   # web UI deps
```

## Dataset

`data/animals` is a symlink to the downloaded dataset
(`~/animals/animals/animals/`), pruned to the 25 classes x 60 images = 1,500.
Accepted layouts:

- Raw: `data/animals/<class>/*.jpg` — trainer auto-splits 70/15/15 stratified.
- Pre-split: `data/animals/train/<class>/...`, plus `val/` and `test/`.

Folders outside the 25 classes are ignored. More images per class = better
accuracy; 100+ per class is a good target if you expand the dataset later.

## Train

```bash
.venv/bin/python -m animal_classifier.train --data data/animals
```

Two phases: head-only (3 epochs, backbone frozen), then fine-tuning
(12 epochs, lower backbone LR). Best checkpoint by val accuracy goes to
`checkpoints/best.pt` (with `classes.json` + `history.json` alongside).
Useful flags: `--arch efficientnet_b0|resnet50`, `--epochs-finetune 20`,
`--batch-size 16` (smaller memory). CPU training takes tens of minutes.

## Faster inference (ONNX) + accuracy options

Export the trained checkpoint to ONNX; the dashboard then automatically uses
the FP32 ONNX model (`checkpoints/best.onnx`) and falls back to PyTorch when
no ONNX file exists. Measured on the test split: PyTorch 94.7% @ 23.3 ms/img,
ONNX FP32 94.7% @ 18.6 ms/img, PyTorch+TTA 96.4% @ 34.5 ms/img. INT8 dynamic
quantization was also exported and measured — it drops to ~57% accuracy and
is slower on MobileNetV3, so it is not used:

```bash
.venv/bin/python -m animal_classifier.export_onnx --checkpoint checkpoints/best.pt
.venv/bin/python scripts/benchmark.py --data data/animals   # acc + ms/image per engine
```

Accuracy boosters:

- **TTA** (test-time augmentation, flip-average): `--tta` on `predict`/`evaluate`.
- **Mixup training**: `--mixup 0.2` with the `train` command (better
  generalization on small datasets; combine with `--epochs-finetune 16` and
  `--num-workers 4`).
- After any retrain, re-run `export_onnx` so the dashboard's fast model stays
  in sync with `best.pt`.

## Evaluate

```bash
.venv/bin/python -m animal_classifier.evaluate --data data/animals --checkpoint checkpoints/best.pt
```

Prints overall + per-class test accuracy; writes `checkpoints/confusion_matrix.csv`.

## Predict from the CLI

```bash
.venv/bin/python -m animal_classifier.predict ~/some/photo.jpg --topk 5
.venv/bin/python -m animal_classifier.predict folder/of/photos/
```

## Web dashboard (simple upload page)

```bash
.venv/bin/python -m uvicorn dashboard.app:app --port 8000
```

Open http://localhost:8000 — drag/drop or browse for an image, click Predict,
get the top prediction + top-5 confidence bars. Before training, the page
shows an amber "Model not trained yet" pill. Set `ANIMAL_MODEL_PATH` to use a
checkpoint outside `checkpoints/best.pt`. See `dashboard/README.md`.

## Streamlit app

```bash
uv pip install --python .venv/bin/python -e ".[streamlit]"   # or: .venv/bin/pip install ".[streamlit]"
.venv/bin/streamlit run streamlit_app.py --server.port 8501
```

Open http://localhost:8501 — upload a JPEG/PNG/WebP photo or take one with
your camera, click Predict, and get the top prediction + top-5 confidence
bars. It uses the same predictor as the FastAPI dashboard (ONNX-first).

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Troubleshooting

- `No images for any of the 25 classes` — check `--data` points at the folder
  that directly contains class folders (or `train/`).
- First training run downloads ImageNet pretrained weights (~20 MB) once.
- Slow on CPU: lower `--batch-size`, or shorten `--epochs-finetune`.
