"""Unified YOLO detector wrapper supporting PyTorch (.pt), ONNX (.onnx), and OpenVINO."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from assistive_detector.models import Detection


class YOLODetector:
    """Runs local CPU/GPU inference via Ultralytics YOLO (YOLO26 / YOLO11)."""

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        device: str = "cpu",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        nms: bool | None = None,
        max_detections: int = 20,
        fallback_path: str | Path | None = None,
    ) -> None:
        from ultralytics import YOLO

        resolved = Path(model_path)
        if not resolved.exists() and fallback_path is not None:
            print(
                f"[INFO] Model '{resolved}' not found; falling back to '{fallback_path}'. "
                "Place your fine-tuned weights at models/best.onnx (or models/best.pt)."
            )
            resolved = Path(fallback_path)

        self.model_path = str(resolved)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.nms = nms
        self.max_detections = int(max_detections)

        self.model = YOLO(self.model_path, task="detect")
        self.class_names: dict[int, str] = {
            int(k): str(v) for k, v in getattr(self.model, "names", {}).items()
        }

    @classmethod
    def from_config(
        cls,
        model_cfg: Mapping[str, Any],
        model_path_override: str | None = None,
        imgsz_override: int | None = None,
        conf_override: float | None = None,
    ) -> "YOLODetector":
        return cls(
            model_path=model_path_override or model_cfg.get("path", "models/best.onnx"),
            fallback_path=None if model_path_override else model_cfg.get("fallback_path", "yolo26n.pt"),
            imgsz=int(imgsz_override or model_cfg.get("imgsz", 640)),
            device=str(model_cfg.get("device", "cpu")),
            conf_threshold=float(conf_override if conf_override is not None else model_cfg.get("conf_threshold", 0.35)),
            iou_threshold=float(model_cfg.get("iou_threshold", 0.45)),
            nms=model_cfg.get("nms"),
            max_detections=int(model_cfg.get("max_detections", 20)),
        )

    def predict(self, frame: np.ndarray) -> list[Detection]:
        """Run object detection on a single BGR frame and return structured detections."""
        kwargs: dict[str, Any] = {
            "source": frame,
            "imgsz": self.imgsz,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "max_det": self.max_detections,
            "device": self.device,
            "verbose": False,
        }
        if self.nms is not None:
            kwargs["nms"] = bool(self.nms)

        results = self.model.predict(**kwargs)
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = result.names if hasattr(result, "names") and result.names else self.class_names
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = (
            boxes.id.cpu().numpy().astype(int) if getattr(boxes, "id", None) is not None else None
        )

        detections: list[Detection] = []
        for idx in range(len(xyxy)):
            cid = int(cls_ids[idx])
            x1, y1, x2, y2 = (float(v) for v in xyxy[idx])
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=str(names.get(cid, str(cid))),
                    confidence=float(confs[idx]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=int(track_ids[idx]) if track_ids is not None else None,
                )
            )
        return detections
