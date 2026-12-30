"""Unit tests for AnnouncementManager anti-repetition and priority rules."""

from assistive_detector.ann_manager import AnnouncementManager, format_announcement_text
from assistive_detector.distance import DistanceEstimator
from assistive_detector.models import Detection, SpatialObject


class FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _obj(cls_name: str, zone: str, dist: float | None = 3.0, conf: float = 0.9) -> SpatialObject:
    return SpatialObject(Detection(0, cls_name, conf, 0, 0, 50, 100), zone=zone, distance_m=dist)  # type: ignore[arg-type]


def test_persistence_and_cooldown_suppress_repeats():
    clock = FakeClock()
    mgr = AnnouncementManager(
        cooldown_seconds=5.0,
        global_min_gap_seconds=1.0,
        min_persistence_frames=2,
        clock=clock,
    )
    # First frame suppressed by persistence filter
    assert mgr.update([_obj("chair", "left", 3.0)]) == []

    # Second consecutive frame announces
    clock.advance(0.1)
    anns = mgr.update([_obj("chair", "left", 3.0)])
    assert len(anns) == 1
    assert anns[0].text == "chair on the left, about 3 meters"

    # Repeat inside cooldown suppressed
    clock.advance(2.0)
    assert mgr.update([_obj("chair", "left", 2.9)]) == []

    # After cooldown expires, announce again
    clock.advance(3.5)
    anns = mgr.update([_obj("chair", "left", 2.9)])
    assert len(anns) == 1
    assert mgr.suppression_rate > 0.4


def test_approach_trigger_and_hazard_priority():
    clock = FakeClock()
    dist_est = DistanceEstimator(suppress_distance_in_speech=["pothole"])
    mgr = AnnouncementManager(
        cooldown_seconds=6.0,
        hazard_cooldown_seconds=3.0,
        global_min_gap_seconds=2.0,
        approach_ratio_threshold=0.35,
        min_persistence_frames=1,
        max_per_frame=1,
        class_priority={"pothole": 10, "chair": 4},
        distance_estimator=dist_est,
        clock=clock,
    )
    # Pothole beats chair due to higher priority, and omits unreliable numeric distance
    anns = mgr.update([_obj("chair", "left", 2.0), _obj("pothole", "ahead", 4.0)])
    assert len(anns) == 1
    assert anns[0].class_name == "pothole"
    assert anns[0].interrupt is True
    assert anns[0].text == "pothole ahead"

    # Rapid approach (>35% closer) re-announces inside hazard cooldown
    clock.advance(0.5)
    anns = mgr.update([_obj("pothole", "ahead", 2.0)])
    assert len(anns) == 1
    assert anns[0].class_name == "pothole"


def test_format_announcement_text_close_object():
    assert format_announcement_text("traffic_cone", "ahead", 1.1) == "traffic cone ahead, about 1 meter"
    assert format_announcement_text("crosswalk", "ahead", 5.0, include_distance=False) == "crosswalk ahead"
