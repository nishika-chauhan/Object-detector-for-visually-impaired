"""Export fine-tuned YOLO weights (.pt) to CPU-friendly ONNX and/or OpenVINO formats.

Usage:
    python scripts/export_model.py --weights models/best.pt --format onnx --imgsz 640
    python scripts/export_model.py --weights models/best.pt --format openvino --int8 --data configs/dataset_nav.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLO weights for CPU-only deployment.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt checkpoint")
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "openvino"],
        help="Target export format",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Export input image size")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 quantization (OpenVINO)")
    parser.add_argument("--data", type=str, default=None, help="Dataset YAML required for INT8 calibration")
    parser.add_argument("--nms", action="store_true", help="Embed NMS in exported graph (if supported)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    export_kwargs = {
        "format": args.format,
        "imgsz": args.imgsz,
        "simplify": args.format == "onnx",
        "opset": args.opset if args.format == "onnx" else None,
        "int8": bool(args.int8),
        "nms": bool(args.nms),
    }
    if args.int8:
        if not args.data:
            raise ValueError("--data is required when using --int8 quantization")
        export_kwargs["data"] = args.data

    export_kwargs = {k: v for k, v in export_kwargs.items() if v is not None}
    exported = model.export(**export_kwargs)
    print(f"[DONE] Exported model to: {exported}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
