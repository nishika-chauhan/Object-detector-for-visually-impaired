"""Geometric pinhole camera baseline for approximate object-distance estimation.

Formula:
    d = (focal_length_px * real_height_m) / bbox_height_px

This is intentionally a lightweight geometric baseline (not metric monocular depth)
and assumes objects are roughly upright and fully visible in the frame.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

from assistive_detector.models import Detection


def compute_focal_length_px(
    known_distance_m: float,
    real_height_m: float,
    observed_bbox_height_px: float,
) -> float:
    """Calibrate pinhole focal length in pixels from one reference measurement."""
    if known_distance_m <= 0 or real_height_m <= 0 or observed_bbox_height_px <= 0:
        raise ValueError("known_distance_m, real_height_m, and observed_bbox_height_px must be > 0")
    return float((observed_bbox_height_px * known_distance_m) / real_height_m)


def evaluate_distance_estimates(
    ground_truth_m: Sequence[float],
    predicted_m: Sequence[float],
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and max error for distance validation shots."""
    if len(ground_truth_m) != len(predicted_m) or len(ground_truth_m) == 0:
        raise ValueError("ground_truth_m and predicted_m must be non-empty sequences of equal length")
    gt = np.asarray(ground_truth_m, dtype=np.float64)
    pred = np.asarray(predicted_m, dtype=np.float64)
    if np.any(gt <= 0):
        raise ValueError("All ground-truth distances must be strictly positive")
    err = pred - gt
    abs_err = np.abs(err)
    return {
        "n_samples": float(len(gt)),
        "mae_m": float(np.mean(abs_err)),
        "rmse_m": float(np.sqrt(np.mean(err ** 2))),
        "mape_pct": float(np.mean(abs_err / gt) * 100.0),
        "max_abs_err_m": float(np.max(abs_err)),
    }


class DistanceEstimator:
    """Estimates approximate distance (meters) from bounding-box pixel height."""

    def __init__(
        self,
        enabled: bool = True,
        focal_length_px: float = 650.0,
        height_priors_m: Mapping[str, float] | None = None,
        min_distance_m: float = 0.3,
        max_distance_m: float = 25.0,
        suppress_distance_in_speech: Iterable[str] | None = None,
    ) -> None:
        if focal_length_px <= 0:
            raise ValueError(f"focal_length_px must be positive, got {focal_length_px}")
        self.enabled = bool(enabled)
        self.focal_length_px = float(focal_length_px)
        self.min_distance_m = float(min_distance_m)
        self.max_distance_m = float(max_distance_m)
        self.height_priors_m = {
            str(k).strip().lower(): float(v)
            for k, v in (height_priors_m or {}).items()
            if float(v) > 0
        }
        self.suppress_distance_in_speech = {
            str(cls).strip().lower() for cls in (suppress_distance_in_speech or ())
        }

    @classmethod
    def from_config(cls, distance_cfg: Mapping) -> "DistanceEstimator":
        return cls(
            enabled=bool(distance_cfg.get("enabled", True)),
            focal_length_px=float(distance_cfg.get("focal_length_px", 650.0)),
            height_priors_m=distance_cfg.get("height_priors_m", {}),
            min_distance_m=float(distance_cfg.get("min_distance_m", 0.3)),
            max_distance_m=float(distance_cfg.get("max_distance_m", 25.0)),
            suppress_distance_in_speech=distance_cfg.get("suppress_distance_in_speech", ()),
        )

    def estimate(self, detection: Detection) -> float | None:
        """Return approximate distance in meters, or `None` if unavailable/disabled."""
        if not self.enabled:
            return None
        cls_name = detection.class_name.strip().lower()
        real_h = self.height_priors_m.get(cls_name)
        box_h = detection.height
        if real_h is None or box_h < 2.0:
            return None
        dist = (self.focal_length_px * real_h) / box_h
        dist = max(self.min_distance_m, min(self.max_distance_m, dist))
        return round(float(dist), 2)

    def should_speak_distance(self, class_name: str, distance_m: float | None) -> bool:
        """Return True when numeric distance is reliable enough to include in speech."""
        if not self.enabled or distance_m is None:
            return False
        return class_name.strip().lower() not in self.suppress_distance_in_speech
