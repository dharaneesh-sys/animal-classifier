"""Train the 25-class animal classifier (two-phase transfer learning).

Phase 1 trains only the new classifier head with the backbone frozen.
Phase 2 unfreezes the backbone at a lower learning rate for fine-tuning.
The best checkpoint (by validation accuracy) is saved to --out/best.pt.

Example:
    python -m animal_classifier.train --data data/animals
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from animal_classifier.classes import CLASSES
from animal_classifier.data import get_dataloaders, validate_dataset
from animal_classifier.model import (
    backbone_and_head_parameters,
    build_model,
    count_parameters,
    freeze_backbone,
    set_bn_eval,
    unfreeze_backbone,
)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    freeze_backbone_bn: bool = False,
    mixup_alpha: float = 0.0,
) -> dict[str, float]:
    """One train (optimizer given) or eval pass. Returns loss/accuracy.

    When ``mixup_alpha > 0`` and training, each batch is mixed with a
    shuffled copy of itself (Mixup): inputs and losses are interpolated by
    lam ~ Beta(alpha, alpha). This regularizes well on small datasets.
    """
    training = optimizer is not None
    model.train(training)
    if training and freeze_backbone_bn:
        set_bn_eval(model)

    total_loss = 0.0
    correct = 0
    seen = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        with torch.set_grad_enabled(training):
            if training and mixup_alpha > 0 and images.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                permutation = torch.randperm(images.size(0), device=device)
                mixed = lam * images + (1.0 - lam) * images[permutation]
                logits = model(mixed)
                loss = lam * criterion(logits, targets) + (1.0 - lam) * criterion(
                    logits, targets[permutation]
                )
            else:
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += float(loss.item()) * images.size(0)
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        seen += images.size(0)

    return {"loss": total_loss / max(seen, 1), "acc": correct / max(seen, 1)}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    arch: str,
    img_size: int,
    val_acc: float,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": list(CLASSES),
            "arch": arch,
            "img_size": img_size,
            "val_acc": val_acc,
        },
        path,
    )


def train(args: argparse.Namespace) -> Path:
    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} (cuda available: {torch.cuda.is_available()})")

    report = validate_dataset(args.data)
    print(f"Dataset: {report['total_selected_images']} images of the 25 classes")
    if report["missing"]:
        print(f"WARNING missing classes (no images): {report['missing']}")
    if report["extra_ignored"]:
        print(f"Ignoring non-selected folders: {report['extra_ignored']}")

    loaders = get_dataloaders(
        args.data,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(loaders[split].dataset)} images")

    model = build_model(args.arch, num_classes=len(CLASSES), pretrained=not args.no_pretrained)
    model.to(device)
    print(f"Model: {args.arch} {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss(
        weight=loaders["class_weights"].to(device),
        label_smoothing=args.label_smoothing,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classes.json").write_text(json.dumps(list(CLASSES), indent=2))

    history: list[dict[str, object]] = []
    best_val_acc = -1.0
    best_path = out_dir / "best.pt"

    def log_epoch(phase: str, epoch: int, train_stats, val_stats, scheduler=None) -> None:
        print(
            f"[{phase} {epoch}] train loss={train_stats['loss']:.4f} acc={train_stats['acc']:.4f} | "
            f"val loss={val_stats['loss']:.4f} acc={val_stats['acc']:.4f}",
            flush=True,
        )
        history.append(
            {"phase": phase, "epoch": epoch, "train": train_stats, "val": val_stats}
        )
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        _ = scheduler

    # ---- Phase 1: head only -------------------------------------------------
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr_head,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs_head, 1))
    for epoch in range(1, args.epochs_head + 1):
        train_stats = run_epoch(
            model, loaders["train"], criterion, device, optimizer,
            freeze_backbone_bn=True, mixup_alpha=args.mixup,
        )
        val_stats = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        log_epoch("head", epoch, train_stats, val_stats)
        if val_stats["acc"] > best_val_acc:
            best_val_acc = val_stats["acc"]
            save_checkpoint(best_path, model, args.arch, args.img_size, best_val_acc)
    print(f"Phase 1 done. Best val acc so far: {best_val_acc:.4f}")

    # ---- Phase 2: fine-tune backbone ---------------------------------------
    if args.epochs_finetune > 0:
        unfreeze_backbone(model)
        backbone_params, head_params = backbone_and_head_parameters(model)
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": args.lr_backbone},
                {"params": head_params, "lr": args.lr_head},
            ],
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs_finetune
        )
        for epoch in range(1, args.epochs_finetune + 1):
            started = time.time()
            train_stats = run_epoch(
                model, loaders["train"], criterion, device, optimizer,
                mixup_alpha=args.mixup,
            )
            val_stats = run_epoch(model, loaders["val"], criterion, device)
            scheduler.step()
            log_epoch("finetune", epoch, train_stats, val_stats)
            print(f"  epoch time: {time.time() - started:.1f}s", flush=True)
            if val_stats["acc"] > best_val_acc:
                best_val_acc = val_stats["acc"]
                save_checkpoint(best_path, model, args.arch, args.img_size, best_val_acc)

    save_checkpoint(out_dir / "last.pt", model, args.arch, args.img_size, best_val_acc)
    if not best_path.is_file():
        save_checkpoint(best_path, model, args.arch, args.img_size, best_val_acc)
    print(f"Done. Best val acc: {best_val_acc:.4f} -> {best_path}")
    return best_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/animals", help="Dataset root (raw class folders or train/val/test).")
    parser.add_argument("--out", default="checkpoints", help="Output directory for checkpoints.")
    parser.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "efficientnet_b0", "resnet50"])
    parser.add_argument("--epochs-head", type=int, default=3)
    parser.add_argument("--epochs-finetune", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup alpha (0=off, 0.2 recommended).")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Random init (slow/weak; for smoke tests only).")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
