"""Export a trained checkpoint to ONNX (+ optional INT8 dynamic quantization).

Measured on this project (MobileNetV3-Large, test split): FP32 ONNX matches
PyTorch accuracy and is modestly faster; INT8 dynamic quantization collapses
accuracy (~57%) and is slower, so the dashboard uses FP32 ONNX only and the
INT8 file is produced here solely as a reference artifact.

Example:
    python -m animal_classifier.export_onnx --checkpoint checkpoints/best.pt
Writes checkpoints/best.onnx and checkpoints/best_int8.onnx.
Requires the `onnx` and `onnxruntime` packages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from animal_classifier.predict import load_checkpoint


def export_checkpoint(
    checkpoint: str | Path,
    out_dir: str | Path = "checkpoints",
    quantize: bool = True,
) -> dict[str, Path]:
    """Export FP32 ONNX and (optionally) an INT8-quantized copy."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Canonical names: the dashboard/benchmark look for best.onnx / best_int8.onnx
    # regardless of the source checkpoint's filename.
    fp32_path = out_dir / "best.onnx"
    int8_path = out_dir / "best_int8.onnx"

    device = torch.device("cpu")
    model, classes, img_size = load_checkpoint(checkpoint, device)
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    torch.onnx.export(
        model,
        dummy,
        fp32_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Wrote {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB, {len(classes)} classes)")

    outputs = {"fp32": fp32_path}
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
        print(f"Wrote {int8_path} ({int8_path.stat().st_size / 1e6:.1f} MB, INT8)")
        outputs["int8"] = int8_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--out", default="checkpoints", help="Directory for .onnx files.")
    parser.add_argument("--no-quantize", action="store_true", help="Only export FP32 ONNX.")
    args = parser.parse_args()
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    export_checkpoint(args.checkpoint, args.out, quantize=not args.no_quantize)
    # Keep classes info beside the ONNX files for lightweight consumers.
    _, classes, _ = load_checkpoint(args.checkpoint, torch.device("cpu"))
    Path(args.out, "classes.json").write_text(json.dumps(classes, indent=2))


if __name__ == "__main__":
    main()
