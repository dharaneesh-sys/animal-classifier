# Animal Classifier — Plan

## Goal
Deep-learning image classifier that labels a photo with one of 25 famous animals.

## The 25 classes (selected from the user's ~90-animal dataset)
bear, bee, butterfly, cat, cow, deer, dog, dolphin, duck, eagle, elephant, fox,
horse, kangaroo, koala, lion, owl, panda, penguin, shark, snake, tiger, turtle,
whale, zebra.

Why these: instantly recognizable, and visually distinct from each other. Left out
on purpose: near-duplicates that waste capacity and cause confusion (antelope/goat/
sheep vs deer; chimpanzee/gorilla/orangutan as a group; crow/pigeon/sparrow;
rat/mouse/hamster), plus tiny/hard-to-see subjects (mosquito, ant-like insects).

## Approaches considered
1. **CNN from scratch** — needs far more than 60 images/class here. Rejected.
2. **Transfer learning (chosen)** — ImageNet-pretrained backbone, replace the head
   for 25 classes, fine-tune. Best accuracy per image and per CPU-minute.
3. **Classical ML on frozen features (SVM etc.)** — simpler, but usually below
   fine-tuning and still needs a neural backbone. Rejected.

## Model
- Default: `mobilenet_v3_large` (CPU-friendly, strong accuracy/size tradeoff).
  Alternatives behind `--arch`: `efficientnet_b0`, `resnet50`.
- Input 224x224, ImageNet normalization (mean/std below in `data.py`).

## Training procedure (two phases)
1. **Head-only** (`--epochs-head`, default 3): backbone frozen, only the new
   25-class head trains at LR 1e-3. Fast, stable start.
2. **Fine-tune** (`--epochs-finetune`, default 12): backbone unfrozen at lower
   LR 1e-4 (head keeps 1e-3), cosine schedule, AdamW, label smoothing 0.1,
   class weights for imbalance, best-val-accuracy checkpoint kept.

## Data
- Source (after pruning): `~/animals/animals/animals/<class>/*.jpg`,
  25 classes x 60 images = 1,500 images. Symlinked into the project as
  `data/animals/` (the symlink, not copies, is what the trainer reads).
- Split: stratified 70/15/15 -> 1,050 train / 225 val / 225 test (42/9/9 per class).
- Both layouts supported: raw `<class>/` folders (auto-split, deterministic seed)
  or pre-split `train/ val/ test/` folders. Folders outside the 25 classes are ignored.
- Augmentation (train only): random resized crop, horizontal flip, rotation,
  color jitter. Val/test: resize + center crop.

## Metrics
- Validation accuracy per epoch; best checkpoint saved by val accuracy.
- Final test report (`evaluate.py`): overall accuracy, per-class accuracy,
  confusion matrix CSV.

## Risks / honest limits
- 60 images/class is small: expect strong-but-imperfect accuracy; more images per
  class is the #1 improvement if results disappoint.
- Bee photos vary hugely in framing (tiny subject) — likely the weakest class.
- CPU training only (integrated AMD GPU, no CUDA): full run takes tens of minutes.

## Phases of work
1. [x] Dataset prune to 25 classes (65 folders deleted, 1,500 images kept).
2. [x] Core package: data / model / train / predict / evaluate + tests.
3. [x] Web dashboard: upload image -> top-5 predictions (`dashboard/`).
4. [x] Smoke tests, train, evaluate, verify dashboard with real uploads.
   - v1 (3 head + 12 finetune): best val 96.89%, test 94.67% (96.44% with TTA).
   - v2 (Mixup 0.2, 3 + 16): best val 97.78%, test 96.44% (96.89% with TTA) — promoted to `checkpoints/best.pt`; v1 kept as `best_v1_backup.pt`.
   - ONNX FP32 (`best.onnx`) matches PyTorch accuracy at ~18ms/img; INT8 measured bad (79% on v2, 57% on v1) and is not used.
5. Done: TTA option, ONNX export, benchmark script. Next if needed: more data per class (biggest gain), efficientnet_b0 comparison.
