"""Horizontal spatial zone mapping (left, ahead, right)."""

from __future__ import annotations

from typing import Iterable

from assistive_detector.models import Detection, Zone


class ZoneMapper:
    """Maps detections into `left`, `ahead`, or `right` navigation zones."""

    def __init__(
        self,
        left_boundary: float = 0.33,
        right_boundary: float = 0.67,
        ground_anchored_classes: Iterable[str] | None = None,
    ) -> None:
        if not (0.0 < left_boundary < right_boundary < 1.0):
            raise ValueError(
                f"Boundaries must satisfy 0 < left < right < 1, got "
                f"left={left_boundary}, right={right_boundary}"
            )
        self.left_boundary = float(left_boundary)
        self.right_boundary = float(right_boundary)
        self.ground_anchored_classes = {
            cls.strip().lower() for cls in (ground_anchored_classes or ())
        }

    @classmethod
    def from_config(cls, spatial_cfg: dict) -> "ZoneMapper":
        return cls(
            left_boundary=float(spatial_cfg.get("left_boundary", 0.33)),
            right_boundary=float(spatial_cfg.get("right_boundary", 0.67)),
            ground_anchored_classes=spatial_cfg.get("ground_anchored_classes", ()),
        )

    def map_point(self, x_px: float, frame_width: int) -> Zone:
        """Assign a normalized horizontal pixel position to `left`, `ahead`, or `right`."""
        if frame_width <= 0:
            raise ValueError(f"frame_width must be positive, got {frame_width}")
        norm_x = max(0.0, min(1.0, x_px / float(frame_width)))
        if norm_x < self.left_boundary:
            return "left"
        if norm_x > self.right_boundary:
            return "right"
        return "ahead"

    def map_detection(self, detection: Detection, frame_width: int) -> Zone:
        """Map a detection to its navigation zone using horizontal box center.

        For ground-hazard classes listed in `ground_anchored_classes`, we clamp
        wide detections slightly toward the horizontal center of the frame if
        they span across the walking corridor so a close hazard directly in front
        is not misclassified to the side.
        """
        if frame_width <= 0:
            raise ValueError(f"frame_width must be positive, got {frame_width}")

        cls_name = detection.class_name.strip().lower()
        if cls_name in self.ground_anchored_classes:
            left_px = self.left_boundary * frame_width
            right_px = self.right_boundary * frame_width
            # If a ground hazard overlaps the majority of the center corridor, report "ahead".
            overlap = max(0.0, min(detection.x2, right_px) - max(detection.x1, left_px))
            corridor_w = max(1.0, right_px - left_px)
            if overlap / corridor_w >= 0.5:
                return "ahead"

        return self.map_point(detection.center_x, frame_width)

    def boundaries_px(self, frame_width: int) -> tuple[int, int]:
        """Return pixel x-coordinates for drawing zone divider lines."""
        return (
            int(round(self.left_boundary * frame_width)),
            int(round(self.right_boundary * frame_width)),
        )
