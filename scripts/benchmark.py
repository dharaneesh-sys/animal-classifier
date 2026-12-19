"""Benchmark accuracy + latency: PyTorch vs ONNX FP32 vs ONNX INT8 (±TTA).

Runs the test split through each engine and prints accuracy and ms/image.
Example:
    .venv/bin/python scripts/benchmark.py --data data/animals
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from animal_classifier.data import get_dataloaders
from animal_classifier.predict import load_checkpoint


def bench_torch(model, loader, device, tta: bool = False) -> tuple[float, float]:
    model.eval()
    correct = total = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            if tta:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
            correct += int((logits.argmax(1).cpu() == targets).sum())
            total += images.size(0)
    elapsed = time.perf_counter() - start
    return correct / max(total, 1), elapsed * 1000 / max(total, 1)


def bench_onnx(session, loader) -> tuple[float, float]:
    correct = total = 0
    start = time.perf_counter()
    for images, targets in loader:
        logits = session.run(None, {"image": images.numpy()})[0]
        correct += int((logits.argmax(1) == targets.numpy()).sum())
        total += images.size(0)
    elapsed = time.perf_counter() - start
    return correct / max(total, 1), elapsed * 1000 / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/animals")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cpu")
    model, classes, img_size = load_checkpoint(args.checkpoint, device)
    loaders = get_dataloaders(
        args.data, batch_size=args.batch_size, img_size=img_size, num_workers=args.num_workers
    )
    test_loader = loaders["test"]
    n = len(test_loader.dataset)
    print(f"Test images: {n} | classes: {len(classes)}")

    acc, ms = bench_torch(model, test_loader, device)
    print(f"PyTorch FP32      acc={acc:.2%}  {ms:.1f} ms/image")
    acc, ms = bench_torch(model, test_loader, device, tta=True)
    print(f"PyTorch FP32+TTA  acc={acc:.2%}  {ms:.1f} ms/image")

    stem = Path(args.checkpoint).stem
    out_dir = Path(args.checkpoint).parent
    for name, filename in (("ONNX FP32", f"{stem}.onnx"), ("ONNX INT8", f"{stem}_int8.onnx")):
        path = out_dir / filename
        if not path.is_file():
            print(f"{name:<16} (missing: {path} — run export_onnx first)")
            continue
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        acc, ms = bench_onnx(session, test_loader)
        print(f"{name:<16} acc={acc:.2%}  {ms:.1f} ms/image")


if __name__ == "__main__":
    main()
