"""Evaluate a checkpoint on the test (or val) split.

Prints overall accuracy and per-class accuracy, and writes the confusion
matrix (counts) to CSV: rows = true class, columns = predicted class.

Example:
    python -m animal_classifier.evaluate --data data/animals --checkpoint checkpoints/best.pt
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from animal_classifier.classes import CLASSES
from animal_classifier.data import get_dataloaders
from animal_classifier.predict import load_checkpoint


def evaluate_split(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    tta: bool = False,
) -> tuple[int, list[int], list[list[int]]]:
    """Return (correct, totals_per_class, confusion[true][pred]).

    With ``tta=True``, logits are averaged over each batch and its horizontal
    flip before argmax.
    """
    model.eval()
    totals = [0] * num_classes
    confusion = [[0] * num_classes for _ in range(num_classes)]
    correct = 0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            if tta:
                logits = (logits + model(torch.flip(images, dims=[3]))) / 2.0
            predicted = logits.argmax(dim=1).cpu().tolist()
            for true_label, pred_label in zip(targets.tolist(), predicted, strict=True):
                totals[true_label] += 1
                confusion[true_label][pred_label] += 1
                if pred_label == true_label:
                    correct += 1
    return correct, totals, confusion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/animals")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--out", default="checkpoints/confusion_matrix.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--tta", action="store_true", help="Average logits over each batch and its horizontal flip.")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, img_size = load_checkpoint(args.checkpoint, device)
    loaders = get_dataloaders(
        args.data, batch_size=args.batch_size, img_size=img_size, num_workers=args.num_workers
    )
    loader = loaders[args.split]

    correct, totals, confusion = evaluate_split(model, loader, device, len(classes), tta=args.tta)
    total = sum(totals)
    print(f"{args.split}: {correct}/{total} correct = {correct / max(total, 1):.2%}")
    print(f"{'class':<14} {'acc':>8} {'n':>5}")
    for idx, label in enumerate(classes):
        acc_text = f"{(confusion[idx][idx] / totals[idx]):.2%}" if totals[idx] else "n/a"
        print(f"{label:<14} {acc_text:>8} {totals[idx]:>5}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred"] + list(classes))
        for label, row in zip(classes, confusion, strict=True):
            writer.writerow([label] + row)
    print(f"Confusion matrix written to {out_path}")


if __name__ == "__main__":
    main()
