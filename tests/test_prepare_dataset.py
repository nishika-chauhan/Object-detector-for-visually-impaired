"""End-to-end test for Option A dataset merging and class remapping."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


def _load_prepare_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dataset.py"
    spec = importlib.util.spec_from_file_location("prepare_dataset", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _touch_img(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xe0fakejpg")


def test_merge_rod_and_roboflow_layouts(tmp_path: Path):
    mod = _load_prepare_module()
    class_map = Path(__file__).resolve().parents[1] / "configs" / "class_map.yaml"

    # Source 1: Ultralytics layout (images/train, labels/train)
    rod = tmp_path / "rod"
    rod.mkdir()
    (rod / "data.yaml").write_text(
        yaml.safe_dump({"names": {0: "Pedestrian", 1: "Electrical Pole", 2: "UnmappedTree"}}),
        encoding="utf-8",
    )
    for i in range(5):
        _touch_img(rod / "images" / "train" / f"img_{i}.jpg")
        lbl = rod / "labels" / "train" / f"img_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        # Class 2 is unmapped and must be dropped; coords > 1.0 must clamp
        lbl.write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.5 0.05 0.6\n2 0.8 0.5 0.2 0.2\n", encoding="utf-8")

    # Source 2: Roboflow layout (train/images, valid/images)
    rf = tmp_path / "pothole"
    rf.mkdir()
    (rf / "data.yaml").write_text(
        yaml.safe_dump({"names": ["Pot-Hole", "Zebra Crossing"]}),
        encoding="utf-8",
    )
    for i in range(5):
        split = "train" if i < 3 else "valid"
        _touch_img(rf / split / "images" / f"ph_{i}.jpg")
        lbl = rf / split / "labels" / f"ph_{i}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("0 0.5 0.8 0.3 0.2\n1 0.5 0.7 0.8 0.2\n", encoding="utf-8")

    out_dir = tmp_path / "unified_nav"
    summary = mod.prepare_dataset(
        sources=[("rod", rod), ("pothole", rf)],
        output_dir=out_dir,
        class_map_path=class_map,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )

    assert summary["nc"] == 15
    assert sum(summary["splits_images"].values()) == 10
    assert (out_dir / "data.yaml").exists()
    assert (out_dir / "dataset_summary.json").exists()

    # Check total mapped boxes across all splits
    total_boxes: dict[str, int] = {}
    for split_counts in summary["splits_boxes"].values():
        for cls_name, cnt in split_counts.items():
            total_boxes[cls_name] = total_boxes.get(cls_name, 0) + cnt
    assert total_boxes["person"] == 5
    assert total_boxes["pole"] == 5
    assert total_boxes["pothole"] == 5
    assert total_boxes["crosswalk"] == 5
    assert "UnmappedTree" in summary["sources"]["rod"]["unmapped_classes"]
