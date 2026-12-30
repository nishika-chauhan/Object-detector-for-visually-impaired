"""Train / fine-tune a YOLO detector (YOLO26n primary or YOLO11n baseline).

Designed to be called from Google Colab (with outputs saved directly to Google Drive)
or from any local GPU machine.

Examples:
    python scripts/train.py --model yolo26n.pt --data /content/rod_yolo26_work/active_data.yaml \
        --project /content/drive/MyDrive/ROD_YOLO26_runs --name yolo26n_nav --epochs 80 --batch 32

    # Resume an interrupted Colab run from last.pt in Drive
    python scripts/train.py --resume /content/drive/MyDrive/ROD_YOLO26_runs/yolo26n_nav/weights/last.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO for visually impaired navigation.")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Base weights (e.g., yolo26n.pt, yolo11n.pt)")
    parser.add_argument("--data", type=str, default=None, help="Path to YOLO dataset data.yaml")
    parser.add_argument("--project", type=str, default="runs/train", help="Output root directory (e.g., Drive path)")
    parser.add_argument("--name", type=str, default="yolo26n_nav", help="Run subfolder name")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32, help="Lower to 16 if T4 hits CUDA OOM")
    parser.add_argument("--device", type=str, default="0", help="'0' for GPU, 'cpu' for CPU")
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-period", type=int, default=10, help="Save periodic checkpoints every N epochs")
    parser.add_argument("--resume", type=str, default=None, help="Path to last.pt to resume interrupted training")
    parser.add_argument("--no-aug", action="store_true", help="Disable extra navigation augmentations (baseline mode)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ultralytics import YOLO

    if args.resume:
        ckpt = Path(args.resume)
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint to resume not found: {ckpt}")
        print(f"[TRAIN] Resuming from checkpoint: {ckpt}")
        model = YOLO(str(ckpt))
        model.train(resume=True)
        return 0

    if not args.data:
        raise ValueError("--data is required when starting a new training run")
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    project_dir = Path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)

    train_kwargs: dict = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "patience": args.patience,
        "workers": args.workers,
        "seed": args.seed,
        "save_period": args.save_period,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": True,
        "cos_lr": True,
    }
    if not args.no_aug:
        train_kwargs.update(
            {
                "mosaic": 1.0,
                "degrees": 5.0,
                "translate": 0.1,
                "scale": 0.5,
                "hsv_h": 0.015,
                "hsv_s": 0.5,
                "hsv_v": 0.4,
                "fliplr": 0.5,
            }
        )

    print(f"[TRAIN] Starting {args.name} with config: {json.dumps(train_kwargs, indent=2)}")
    model = YOLO(args.model)
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", project_dir / args.name))
    meta = {
        "model": args.model,
        "data": str(data_yaml),
        "run_dir": str(save_dir),
        "best_weights": str(save_dir / "weights" / "best.pt"),
        "last_weights": str(save_dir / "weights" / "last.pt"),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
    }
    (save_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Best weights saved at: {meta['best_weights']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
