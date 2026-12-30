"""Unit tests for geometric pinhole distance estimation & calibration."""

import pytest

from assistive_detector.distance import (
    DistanceEstimator,
    compute_focal_length_px,
    evaluate_distance_estimates,
)
from assistive_detector.models import Detection


def test_focal_length_and_distance_roundtrip():
    # Known 1.7m person at 3.4m appearing 325 px tall -> f = 650 px
    f_px = compute_focal_length_px(known_distance_m=3.4, real_height_m=1.7, observed_bbox_height_px=325.0)
    assert f_px == pytest.approx(650.0)

    est = DistanceEstimator(focal_length_px=f_px, height_priors_m={"person": 1.7})
    det = Detection(0, "person", 0.9, 100, 50, 200, 375)  # h = 325 px
    assert est.estimate(det) == pytest.approx(3.4, abs=0.01)


def test_clamping_unknown_class_and_speech_suppression():
    est = DistanceEstimator(
        focal_length_px=600.0,
        height_priors_m={"person": 1.7, "pothole": 0.4},
        min_distance_m=0.5,
        max_distance_m=15.0,
        suppress_distance_in_speech=["pothole"],
    )
    assert est.estimate(Detection(0, "unknown_obj", 0.8, 0, 0, 50, 100)) is None
    assert est.estimate(Detection(0, "person", 0.9, 0, 0, 100, 4000)) == 0.5
    assert est.estimate(Detection(0, "person", 0.9, 0, 0, 10, 5)) == 15.0
    assert est.should_speak_distance("person", 3.2) is True
    assert est.should_speak_distance("pothole", 2.0) is False


def test_evaluate_distance_estimates():
    metrics = evaluate_distance_estimates([2.0, 4.0], [2.2, 3.6])
    assert metrics["n_samples"] == 2.0
    assert metrics["mae_m"] == pytest.approx(0.3)
    assert metrics["max_abs_err_m"] == pytest.approx(0.4)
    assert metrics["mape_pct"] == pytest.approx(10.0)
