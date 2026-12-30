"""Calibrate pinhole focal length and validate geometric distance estimates.

Single-shot calibration example:
    python scripts/calibrate_camera.py --known-distance 2.0 --real-height 1.70 --bbox-height 320

Validation against measured CSV shots (columns: class_name,ground_truth_m,bbox_height_px):
    python scripts/calibrate_camera.py --focal-length 650 --config configs/default.yaml --eval-csv shots.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from assistive_detector.config import load_config
from assistive_detector.distance import (
    DistanceEstimator,
    compute_focal_length_px,
    evaluate_distance_estimates,
)
from assistive_detector.models import Detection


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate and validate geometric distance baseline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--known-distance", type=float, default=None, help="Measured distance in meters")
    parser.add_argument("--real-height", type=float, default=None, help="Object real height in meters")
    parser.add_argument("--bbox-height", type=float, default=None, help="Observed bbox height in pixels")
    parser.add_argument("--focal-length", type=float, default=None, help="Override focal_length_px for CSV eval")
    parser.add_argument("--eval-csv", type=str, default=None, help="CSV with class_name,ground_truth_m,bbox_height_px")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save validation metrics JSON")
    args = parser.parse_args()

    calibrated_f = args.focal_length
    if args.known_distance is not None or args.real_height is not None or args.bbox_height is not None:
        if None in (args.known_distance, args.real_height, args.bbox_height):
            raise ValueError("Provide all three: --known-distance, --real-height, and --bbox-height")
        calibrated_f = compute_focal_length_px(
            known_distance_m=args.known_distance,
            real_height_m=args.real_height,
            observed_bbox_height_px=args.bbox_height,
        )
        print(f"[CALIBRATION] Estimated focal_length_px = {calibrated_f:.2f}")
        print(f"[CALIBRATION] Update `distance.focal_length_px: {calibrated_f:.2f}` in {args.config}")

    if args.eval_csv:
        cfg = load_config(args.config)
        dist_cfg = dict(cfg.get("distance", {}))
        if calibrated_f is not None:
            dist_cfg["focal_length_px"] = float(calibrated_f)
        estimator = DistanceEstimator.from_config(dist_cfg)

        gt_list: list[float] = []
        pred_list: list[float] = []
        skipped = 0
        with Path(args.eval_csv).open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cls_name = row["class_name"].strip()
                gt_m = float(row["ground_truth_m"])
                bh_px = float(row["bbox_height_px"])
                det = Detection(0, cls_name, 1.0, 0.0, 0.0, 50.0, bh_px)
                pred_m = estimator.estimate(det)
                if pred_m is None:
                    skipped += 1
                    continue
                gt_list.append(gt_m)
                pred_list.append(pred_m)

        metrics = evaluate_distance_estimates(gt_list, pred_list)
        metrics["focal_length_px"] = estimator.focal_length_px
        metrics["skipped_rows"] = float(skipped)
        print(f"[VALIDATION] {json.dumps(metrics, indent=2)}")
        if args.output_json:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            print(f"[SAVED] {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
