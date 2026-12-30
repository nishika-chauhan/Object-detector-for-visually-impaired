"""Real-time webcam / video assistive detection pipeline with CLI entrypoint."""

from __future__ import annotations

import argparse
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
from assistive_detector.speech import Pyttsx3SpeechBackend, SpeechBackend, build_speech_backend

# Color palette (BGR)
_ZONE_COLORS = {
    "left": (255, 190, 60),
    "ahead": (0, 80, 255),
    "right": (80, 220, 120),
}


def annotate_frame(
    frame: np.ndarray,
    objects: list[SpatialObject],
    zone_mapper: ZoneMapper,
    fps: float,
    show_zones: bool = True,
    show_fps: bool = True,
    show_distance: bool = True,
    muted: bool = False,
) -> np.ndarray:
    """Draw spatial zones, detections, distance estimates, and HUD onto a frame copy."""
    import cv2

    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if show_zones:
        lx, rx = zone_mapper.boundaries_px(w)
        cv2.line(canvas, (lx, 0), (lx, h), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.line(canvas, (rx, 0), (rx, h), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, "LEFT", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
        cv2.putText(canvas, "AHEAD", (lx + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
        cv2.putText(canvas, "RIGHT", (rx + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)

    for obj in objects:
        det = obj.detection
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = _ZONE_COLORS.get(obj.zone, (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        parts = [f"{det.class_name} {det.confidence:.2f}", obj.zone.upper()]
        if show_distance and obj.distance_m is not None:
            parts.append(f"~{obj.distance_m:.1f}m")
        label = " | ".join(parts)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(canvas, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    if show_fps:
        status = f"FPS: {fps:.1f}" + (" [MUTED]" if muted else "")
        cv2.putText(canvas, status, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    return canvas


def run_pipeline(
    cfg: dict[str, Any],
    detector: YOLODetector | Any,
    speech: SpeechBackend | None = None,
    source_override: str | int | None = None,
    display_override: bool | None = None,
    max_frames: int = 0,
) -> dict[str, Any]:
    """Run the real-time detection, spatial mapping, distance, and speech loop."""
    import cv2

    cam_cfg = cfg.get("camera", {})
    disp_cfg = cfg.get("display", {})
    spatial_mapper = ZoneMapper.from_config(cfg.get("spatial", {}))
    dist_est = DistanceEstimator.from_config(cfg.get("distance", {}))
    ann_mgr = AnnouncementManager.from_config(
        cfg.get("announcements", {}),
        distance_estimator=dist_est,
    )

    show_window = bool(disp_cfg.get("enabled", True)) if display_override is None else bool(display_override)
    window_name = str(disp_cfg.get("window_name", "Assistive Object Detector"))

    raw_source = source_override if source_override is not None else cam_cfg.get("source", 0)
    if isinstance(raw_source, str) and raw_source.isdigit():
        source: int | str = int(raw_source)
    else:
        source = raw_source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")

    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 480)))

    if speech is None:
        speech = build_speech_backend(
            cfg.get("speech", {}),
            enabled=bool(cfg.get("announcements", {}).get("enabled", True)),
        )
    speech.start()

    fps_limit = float(cam_cfg.get("fps_limit", 0) or 0)
    min_frame_time = (1.0 / fps_limit) if fps_limit > 0 else 0.0

    frame_count = 0
    timings_ms: dict[str, list[float]] = {
        "capture": [],
        "infer": [],
        "post": [],
        "render": [],
        "total": [],
    }
    t_start_wall = time.perf_counter()
    fps_ema = 0.0

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok:
                break

            detections = detector.predict(frame)
            t2 = time.perf_counter()

            h, w = frame.shape[:2]
            spatial_objs = [
                SpatialObject(
                    detection=det,
                    zone=spatial_mapper.map_detection(det, w),
                    distance_m=dist_est.estimate(det),
                )
                for det in detections
            ]
            announcements = ann_mgr.update(spatial_objs)
            for ann in announcements:
                speech.speak(ann)
            t3 = time.perf_counter()

            inst_dt = max(1e-6, t3 - t0)
            inst_fps = 1.0 / inst_dt
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            if show_window:
                muted = isinstance(speech, Pyttsx3SpeechBackend) and speech.muted
                annotated = annotate_frame(
                    frame=frame,
                    objects=spatial_objs,
                    zone_mapper=spatial_mapper,
                    fps=fps_ema,
                    show_zones=bool(disp_cfg.get("show_zones", True)),
                    show_fps=bool(disp_cfg.get("show_fps", True)),
                    show_distance=bool(disp_cfg.get("show_distance", True)),
                    muted=muted,
                )
                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m") and isinstance(speech, Pyttsx3SpeechBackend):
                    state = "MUTED" if speech.toggle_mute() else "UNMUTED"
                    print(f"[INFO] TTS {state}")
                if key == ord("s"):
                    out_dir = Path("outputs/snapshots")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    snap = out_dir / f"snap_{int(time.time())}.jpg"
                    cv2.imwrite(str(snap), annotated)
                    print(f"[INFO] Saved snapshot: {snap}")
            t4 = time.perf_counter()

            timings_ms["capture"].append((t1 - t0) * 1000.0)
            timings_ms["infer"].append((t2 - t1) * 1000.0)
            timings_ms["post"].append((t3 - t2) * 1000.0)
            timings_ms["render"].append((t4 - t3) * 1000.0)
            timings_ms["total"].append((t4 - t0) * 1000.0)

            frame_count += 1
            if max_frames > 0 and frame_count >= max_frames:
                break

            if min_frame_time > 0:
                rem = min_frame_time - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        speech.stop()

    wall_s = max(1e-6, time.perf_counter() - t_start_wall)
    summary = {
        "frames": frame_count,
        "wall_seconds": round(wall_s, 3),
        "avg_fps": round(frame_count / wall_s, 2),
        "mean_ms": {k: round(float(np.mean(v)), 2) if v else 0.0 for k, v in timings_ms.items()},
        "p95_ms": {k: round(float(np.percentile(v, 95)), 2) if v else 0.0 for k, v in timings_ms.items()},
        "announcements": {
            "candidates": ann_mgr.total_candidates,
            "spoken": ann_mgr.total_announced,
            "suppressed": ann_mgr.total_suppressed,
            "suppression_rate": round(ann_mgr.suppression_rate, 4),
        },
    }
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Real-time assistive YOLO object detector")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="Override model path (.pt / .onnx / OpenVINO)")
    parser.add_argument("--source", type=str, default=None, help="Webcam index (0) or video file path")
    parser.add_argument("--imgsz", type=int, default=None, help="Inference image size (e.g., 640 or 416)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI preview window")
    parser.add_argument("--no-speech", action="store_true", help="Disable offline TTS speech output")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until quit)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config(args.config)
    detector = YOLODetector.from_config(
        cfg.get("model", {}),
        model_path_override=args.model,
        imgsz_override=args.imgsz,
        conf_override=args.conf,
    )
    speech = build_speech_backend(
        cfg.get("speech", {}),
        enabled=(not args.no_speech) and bool(cfg.get("announcements", {}).get("enabled", True)),
    )
    summary = run_pipeline(
        cfg=cfg,
        detector=detector,
        speech=speech,
        source_override=args.source,
        display_override=False if args.no_display else None,
        max_frames=args.max_frames,
    )
    print(f"[SUMMARY] Processed {summary['frames']} frames at {summary['avg_fps']} FPS")
    print(f"[SUMMARY] Mean latency (ms): {summary['mean_ms']}")
    print(f"[SUMMARY] Announcements: {summary['announcements']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
