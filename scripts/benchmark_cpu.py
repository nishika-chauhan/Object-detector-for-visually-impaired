"""CPU-only full-pipeline latency & FPS benchmark (supports comparing yolo26n vs yolo11n).

Usage examples:
    python scripts/benchmark_cpu.py --models models/best.onnx yolo11n.pt --frames 60 --imgsz 640
    python scripts/benchmark_cpu.py --models yolo26n.pt yolo11n.pt --video test_walk.mp4 --frames 100
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from assistive_detector.ann_manager import AnnouncementManager
from assistive_detector.config import load_config
from assistive_detector.detector import YOLODetector
from assistive_detector.distance import DistanceEstimator
from assistive_detector.models import SpatialObject
from assistive_detector.spatial import ZoneMapper
from assistive_detector.speech import NullSpeechBackend


def _load_frames(video_path: str | None, count: int, width: int, height: int) -> list[np.ndarray]:
    if video_path:
        import cv2

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open benchmark video: {video_path}")
        frames: list[np.ndarray] = []
        while len(frames) < count:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if not frames:
            raise RuntimeError(f"No frames read from {video_path}")
        return frames

    rng = np.random.default_rng(42)
    return [rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8) for _ in range(min(count, 8))]


def benchmark_model(
    model_path: str,
    cfg: dict[str, Any],
    frames: list[np.ndarray],
    total_frames: int,
    warmup: int,
    imgsz: int,
) -> dict[str, Any]:
    detector = YOLODetector(
        model_path=model_path,
        imgsz=imgsz,
        device="cpu",
        conf_threshold=float(cfg["model"].get("conf_threshold", 0.35)),
        iou_threshold=float(cfg["model"].get("iou_threshold", 0.45)),
        nms=cfg["model"].get("nms"),
    )
    zone_mapper = ZoneMapper.from_config(cfg.get("spatial", {}))
    dist_est = DistanceEstimator.from_config(cfg.get("distance", {}))
    ann_mgr = AnnouncementManager.from_config(cfg.get("announcements", {}), distance_estimator=dist_est)
    speech = NullSpeechBackend(record=True)

    # Warmup
    for i in range(warmup):
        detector.predict(frames[i % len(frames)])

    t_infer: list[float] = []
    t_post: list[float] = []
    t_total: list[float] = []

    for i in range(total_frames):
        frame = frames[i % len(frames)]
        h, w = frame.shape[:2]

        t0 = time.perf_counter()
        dets = detector.predict(frame)
        t1 = time.perf_counter()

        objs = [
            SpatialObject(
                detection=d,
                zone=zone_mapper.map_detection(d, w),
                distance_m=dist_est.estimate(d),
            )
            for d in dets
        ]
        for ann in ann_mgr.update(objs):
            speech.speak(ann)
        t2 = time.perf_counter()

        t_infer.append((t1 - t0) * 1000.0)
        t_post.append((t2 - t1) * 1000.0)
        t_total.append((t2 - t0) * 1000.0)

    mean_total = float(np.mean(t_total))
    return {
        "model": model_path,
        "imgsz": imgsz,
        "frames": total_frames,
        "avg_fps": round(1000.0 / max(1e-6, mean_total), 2),
        "infer_mean_ms": round(float(np.mean(t_infer)), 2),
        "infer_p95_ms": round(float(np.percentile(t_infer, 95)), 2),
        "post_mean_ms": round(float(np.mean(t_post)), 2),
        "total_mean_ms": round(mean_total, 2),
        "total_median_ms": round(float(np.median(t_total)), 2),
        "total_p95_ms": round(float(np.percentile(t_total, 95)), 2),
        "announcements_spoken": len(speech.spoken),
        "suppression_rate": round(ann_mgr.suppression_rate, 4),
    }


def _save_plot(results: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [Path(r["model"]).name for r in results]
    infer_ms = [r["infer_mean_ms"] for r in results]
    post_ms = [r["post_mean_ms"] for r in results]

    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(labels)), 4.5))
    ax.bar(labels, infer_ms, label="Inference (ms)", color="#2563eb")
    ax.bar(labels, post_ms, bottom=infer_ms, label="Zone + Distance + Announce (ms)", color="#f59e0b")
    ax.set_ylabel("Mean latency per frame (ms)")
    ax.set_title("CPU-Only Full-Pipeline Latency Breakdown")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark CPU-only assistive YOLO pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--models", nargs="+", required=True, help="One or more model paths to compare")
    parser.add_argument("--video", type=str, default=None, help="Optional video file (else synthetic frames)")
    parser.add_argument("--frames", type=int, default=60, help="Measured frames per model")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup frames per model")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", type=str, default="outputs/benchmark")
    args = parser.parse_args()

    cfg = load_config(args.config)
    frames = _load_frames(args.video, args.frames, args.width, args.height)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for model_path in args.models:
        print(f"[BENCH] Running {model_path} ({args.frames} frames @ imgsz={args.imgsz}) ...")
        res = benchmark_model(model_path, cfg, frames, args.frames, args.warmup, args.imgsz)
        results.append(res)
        print(f"[RESULT] {res}")

    meta = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "source": args.video or f"synthetic_{args.width}x{args.height}",
        "results": results,
    }
    json_path = out_dir / "cpu_benchmark.json"
    csv_path = out_dir / "cpu_benchmark.csv"
    plot_path = out_dir / "cpu_benchmark.png"

    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    _save_plot(results, plot_path)

    print(f"[SAVED] {json_path}, {csv_path}, {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
