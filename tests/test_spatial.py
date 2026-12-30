"""Unit tests for left/ahead/right spatial zone mapping."""

import pytest

from assistive_detector.models import Detection
from assistive_detector.spatial import ZoneMapper


def _det(cls_name: str, x1: float, x2: float, y1: float = 100.0, y2: float = 300.0) -> Detection:
    return Detection(0, cls_name, 0.9, x1, y1, x2, y2)


def test_equal_thirds_mapping():
    mapper = ZoneMapper(left_boundary=0.33, right_boundary=0.67)
    assert mapper.map_detection(_det("person", 20, 120), frame_width=640) == "left"
    assert mapper.map_detection(_det("person", 260, 380), frame_width=640) == "ahead"
    assert mapper.map_detection(_det("person", 500, 620), frame_width=640) == "right"


def test_ground_anchored_wide_hazard_maps_ahead():
    mapper = ZoneMapper(
        left_boundary=0.33,
        right_boundary=0.67,
        ground_anchored_classes=["pothole", "stairs"],
    )
    # Center x is slightly left (0.29), but box overlaps >50% of center corridor
    wide_pothole = _det("pothole", 0, 370)
    assert mapper.map_detection(wide_pothole, frame_width=640) == "ahead"

    # Far-left pothole stays left
    left_pothole = _det("pothole", 10, 120)
    assert mapper.map_detection(left_pothole, frame_width=640) == "left"


def test_boundaries_px_and_validation():
    mapper = ZoneMapper(0.3, 0.7)
    assert mapper.boundaries_px(1000) == (300, 700)
    with pytest.raises(ValueError):
        ZoneMapper(0.7, 0.3)
    with pytest.raises(ValueError):
        mapper.map_point(10, 0)
