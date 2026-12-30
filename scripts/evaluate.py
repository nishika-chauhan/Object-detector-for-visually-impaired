"""Evaluate a trained YOLO model on the held-out test split and save metrics & plots.

Usage:
    python scripts/evaluate.py --weights models/best.pt --data data/unified_nav/data.yaml --split test
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _save_per_class_plot(rows: list[dict], out_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [r for r in rows if r["ap50"] is not None]
    if not valid:
        return
    valid.sort(key=lambda r: r["ap50"])
    names = [r["class_name"] for r in valid]
    ap50 = [r["ap50"] for r in valid]

    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(names))))
    ax.barh(names, ap50, color="#2563eb")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AP@0.50")
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO detector on held-out test set.")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt / .onnx / OpenVINO model")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset data.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out-dir", type=str, default="outputs/eval")
    args = parser.parse_args()

    from ultralytics import YOLO

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights, task="detect")
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        plots=True,
        project=str(out_dir),
        name=f"{Path(args.weights).stem}_{args.split}",
        exist_ok=True,
    )

    p = float(metrics.box.mp)
    r = float(metrics.box.mr)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    overall = {
        "weights": args.weights,
        "data": args.data,
        "split": args.split,
        "imgsz": args.imgsz,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
    }

    names = getattr(model, "names", {})
    ap_class_index = list(getattr(metrics.box, "ap_class_index", []))
    ap50_arr = list(getattr(metrics.box, "ap50", []))
    ap_arr = list(getattr(metrics.box, "ap", []))

    rows: list[dict] = []
    for i, cid in enumerate(ap_class_index):
        rows.append(
            {
                "class_id": int(cid),
                "class_name": str(names.get(int(cid), cid)),
                "ap50": round(float(ap50_arr[i]), 4) if i < len(ap50_arr) else None,
                "ap50_95": round(float(ap_arr[i]), 4) if i < len(ap_arr) else None,
            }
        )

    json_path = out_dir / f"{Path(args.weights).stem}_{args.split}_metrics.json"
    csv_path = out_dir / f"{Path(args.weights).stem}_{args.split}_per_class.csv"
    plot_path = out_dir / f"{Path(args.weights).stem}_{args.split}_ap50.png"

    json_path.write_text(json.dumps({"overall": overall, "per_class": rows}, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["class_id", "class_name", "ap50", "ap50_95"])
        writer.writeheader()
        writer.writerows(rows)

    _save_per_class_plot(rows, plot_path, f"Per-Class AP@50 ({Path(args.weights).name}, {args.split})")

    print(f"[OVERALL] {json.dumps(overall, indent=2)}")
    print(f"[SAVED] {json_path}, {csv_path}, {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
