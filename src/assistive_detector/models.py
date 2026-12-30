"""Lightweight data structures shared across the assistive detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Zone = Literal["left", "ahead", "right"]


@dataclass(frozen=True)
class Detection:
    """Single bounding-box detection produced by the YOLO detector."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def bottom_y(self) -> float:
        return self.y2


@dataclass(frozen=True)
class SpatialObject:
    """Detection enriched with horizontal zone and optional geometric distance estimate."""

    detection: Detection
    zone: Zone
    distance_m: float | None = None
    distance_is_approximate: bool = True

    @property
    def class_name(self) -> str:
        return self.detection.class_name

    @property
    def confidence(self) -> float:
        return self.detection.confidence


@dataclass(frozen=True)
class Announcement:
    """Prioritized speech utterance queued for offline TTS delivery."""

    text: str
    class_name: str
    zone: Zone
    priority: int
    distance_m: float | None = None
    timestamp: float = 0.0
    interrupt: bool = False
