"""Merge and remap YOLO-format Option A datasets (ROD-Dataset + Roboflow supplements).

Usage example:
    python scripts/prepare_dataset.py \
        --source rod=/path/to/rod_dataset \
        --source pothole=/path/to/roboflow_potholes \
        --source curb=/path/to/roboflow_curbs \
        --source crosswalk=/path/to/roboflow_crosswalks \
        --output data/unified_nav \
        --class-map configs/class_map.yaml \
        --val-ratio 0.2 --test-ratio 0.1 --seed 42

Each source directory must contain a `data.yaml` (Ultralytics YOLO format) and
image/label splits (either `train/`, `valid/` or `val/`, `test/`, OR flat
`images/` + `labels/`). Images with no mapped boxes are dropped unless
`--keep-empty` is passed.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").replace("-", " ").split())


def load_class_map(class_map_path: Path) -> tuple[dict[int, str], dict[str, int]]:
    with class_map_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    target_classes = {int(k): str(v) for k, v in data["target_classes"].items()}
    name_to_id = {normalize_name(v): k for k, v in target_classes.items()}

    lookup: dict[str, int] = dict(name_to_id)
    for target_name, aliases in (data.get("synonyms") or {}).items():
        tid = name_to_id.get(normalize_name(str(target_name)))
        if tid is None:
            raise ValueError(f"Synonym target {target_name!r} not in target_classes")
        for alias in aliases:
            lookup[normalize_name(str(alias))] = tid
    return target_classes, lookup


def load_source_names(source_dir: Path) -> dict[int, str]:
    yaml_candidates = [source_dir / "data.yaml", source_dir / "dataset.yaml"]
    yaml_path = next((p for p in yaml_candidates if p.exists()), None)
    if yaml_path is None:
        raise FileNotFoundError(f"No data.yaml found in source directory: {source_dir}")
    with yaml_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    names = data.get("names")
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    raise ValueError(f"Invalid or missing 'names' field in {yaml_path}")


def discover_pairs(source_dir: Path) -> list[tuple[str | None, Path, Path]]:
    """Find (existing_split_or_None, image_path, label_path) tuples inside a YOLO dataset."""
    pairs: list[tuple[str | None, Path, Path]] = []

    # Case 1: split/{images,labels} (Roboflow standard: train, valid, test)
    split_aliases = {"train": "train", "val": "val", "valid": "val", "test": "test"}
    found_split_layout = False
    for folder_name, canonical in split_aliases.items():
        img_dir = source_dir / folder_name / "images"
        lbl_dir = source_dir / folder_name / "labels"
        if img_dir.is_dir():
            found_split_layout = True
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() in IMAGE_EXTS:
                    pairs.append((canonical, img_path, lbl_dir / f"{img_path.stem}.txt"))

    if found_split_layout:
        return pairs

    # Case 2: {images,labels}/split (Ultralytics standard)
    images_root = source_dir / "images"
    labels_root = source_dir / "labels"
    if images_root.is_dir():
        for folder_name, canonical in split_aliases.items():
            img_dir = images_root / folder_name
            lbl_dir = labels_root / folder_name
            if img_dir.is_dir():
                found_split_layout = True
                for img_path in sorted(img_dir.iterdir()):
                    if img_path.suffix.lower() in IMAGE_EXTS:
                        pairs.append((canonical, img_path, lbl_dir / f"{img_path.stem}.txt"))
        if found_split_layout:
            return pairs

        # Case 3: flat images/ and labels/
        for img_path in sorted(images_root.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTS:
                pairs.append((None, img_path, labels_root / f"{img_path.stem}.txt"))
        return pairs

    raise FileNotFoundError(
        f"Unsupported YOLO layout in {source_dir}. Expected train/images or images/train."
    )


def remap_label_file(
    label_path: Path,
    source_id_to_target_id: dict[int, int],
) -> tuple[list[str], list[int]]:
    """Remap YOLO detection label lines and clamp normalized coordinates into [0, 1]."""
    if not label_path.exists():
        return [], []
    out_lines: list[str] = []
    target_ids: list[int] = []
    with label_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            parts = raw_line.strip().split()
            if len(parts) < 5:
                continue
            try:
                src_cid = int(float(parts[0]))
            except ValueError:
                continue
            if src_cid not in source_id_to_target_id:
                continue
            tid = source_id_to_target_id[src_cid]
            try:
                xc, yc, bw, bh = (float(parts[i]) for i in range(1, 5))
            except ValueError:
                continue
            if bw <= 0 or bh <= 0:
                continue
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            out_lines.append(f"{tid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            target_ids.append(tid)
    return out_lines, target_ids


def parse_source_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        path = Path(raw)
        return path.name, path
    name, path_str = raw.split("=", 1)
    return name.strip(), Path(path_str.strip())


def prepare_dataset(
    sources: list[tuple[str, Path]],
    output_dir: Path,
    class_map_path: Path,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    keep_empty: bool = False,
    preserve_splits: bool = False,
    max_per_source: int = 0,
    copy_files: bool = True,
) -> dict[str, Any]:
    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")

    target_classes, synonym_lookup = load_class_map(class_map_path)
    rng = random.Random(seed)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_image_counts: Counter[str] = Counter()
    split_box_counts: dict[str, Counter[str]] = defaultdict(Counter)
    source_stats: dict[str, dict[str, Any]] = {}

    for src_name, src_dir in sources:
        src_names = load_source_names(src_dir)
        id_map: dict[int, int] = {}
        unmapped: list[str] = []
        for sid, raw_cname in src_names.items():
            tid = synonym_lookup.get(normalize_name(raw_cname))
            if tid is not None:
                id_map[sid] = tid
            else:
                unmapped.append(raw_cname)

        pairs = discover_pairs(src_dir)
        rng.shuffle(pairs)

        kept: list[tuple[str | None, Path, list[str], list[int]]] = []
        dropped_empty = 0
        for orig_split, img_path, lbl_path in pairs:
            remapped_lines, tids = remap_label_file(lbl_path, id_map)
            if not remapped_lines and not keep_empty:
                dropped_empty += 1
                continue
            kept.append((orig_split, img_path, remapped_lines, tids))
            if max_per_source > 0 and len(kept) >= max_per_source:
                break

        # Assign split
        n = len(kept)
        n_test = int(round(n * test_ratio))
        n_val = int(round(n * val_ratio))

        assigned: list[tuple[str, Path, list[str], list[int]]] = []
        for idx, (orig_split, img_path, lines, tids) in enumerate(kept):
            if preserve_splits and orig_split in {"train", "val", "test"}:
                split = orig_split
            elif idx < n_test:
                split = "test"
            elif idx < n_test + n_val:
                split = "val"
            else:
                split = "train"
            assigned.append((split, img_path, lines, tids))

        for idx, (split, img_path, lines, tids) in enumerate(assigned):
            out_stem = f"{src_name}_{idx:06d}_{img_path.stem}"
            dst_img = output_dir / "images" / split / f"{out_stem}{img_path.suffix.lower()}"
            dst_lbl = output_dir / "labels" / split / f"{out_stem}.txt"

            if copy_files:
                shutil.copy2(img_path, dst_img)
            else:
                dst_img.symlink_to(img_path.resolve())
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            split_image_counts[split] += 1
            for tid in tids:
                split_box_counts[split][target_classes[tid]] += 1

        source_stats[src_name] = {
            "path": str(src_dir),
            "mapped_classes": {src_names[k]: target_classes[v] for k, v in id_map.items()},
            "unmapped_classes": unmapped,
            "images_kept": len(assigned),
            "images_dropped_empty": dropped_empty,
        }

    # Write unified data.yaml
    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(target_classes),
        "names": target_classes,
    }
    yaml_out = output_dir / "data.yaml"
    yaml_out.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    summary = {
        "output_dir": str(output_dir),
        "data_yaml": str(yaml_out),
        "nc": len(target_classes),
        "names": target_classes,
        "splits_images": dict(split_image_counts),
        "splits_boxes": {s: dict(c) for s, c in split_box_counts.items()},
        "sources": source_stats,
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge & remap Option A YOLO navigation datasets.")
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Dataset source as `name=/path/to/dataset` (pass multiple times).",
    )
    parser.add_argument("--output", type=str, default="data/unified_nav", help="Output dataset root.")
    parser.add_argument("--class-map", type=str, default="configs/class_map.yaml", help="Class mapping YAML.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Held-out test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits.")
    parser.add_argument("--keep-empty", action="store_true", help="Retain images with zero mapped boxes.")
    parser.add_argument("--preserve-splits", action="store_true", help="Keep original train/val/test splits.")
    parser.add_argument("--max-per-source", type=int, default=0, help="Optional cap per source (0 = no cap).")
    parser.add_argument("--symlink", action="store_true", help="Symlink images instead of copying.")
    args = parser.parse_args()

    sources = [parse_source_arg(s) for s in args.source]
    summary = prepare_dataset(
        sources=sources,
        output_dir=Path(args.output),
        class_map_path=Path(args.class_map),
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        keep_empty=args.keep_empty,
        preserve_splits=args.preserve_splits,
        max_per_source=args.max_per_source,
        copy_files=not args.symlink,
    )
    print(f"[DONE] Unified dataset written to: {summary['output_dir']}")
    print(f"[SPLITS] Images: {summary['splits_images']}")
    for split, counts in summary["splits_boxes"].items():
        print(f"[BOXES:{split}] {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
