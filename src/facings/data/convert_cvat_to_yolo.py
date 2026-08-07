"""Convert a CVAT/COCO export into the YOLO dataset layout.

Maps class names to indices defined in --data-config, assigns each image to
a split from --splits (data/splits/{train,val,test}.txt, matched by
filename), and reports unknown classes / out-of-range / tiny boxes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cvat-export", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--images-dir", type=Path, default=None,
        help="Where to find the source image files (defaults to the export file's directory).",
    )
    parser.add_argument("--report", type=Path, default=Path("runs/reports/convert_cvat_to_yolo_summary.csv"))
    return parser.parse_args()


def load_class_map(data_config: Path) -> dict[str, int]:
    with data_config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    names = config.get("names", {})
    return {v: int(k) for k, v in names.items()}


def load_split_membership(splits_dir: Path) -> dict[str, str]:
    membership: dict[str, str] = {}
    for split in SPLITS:
        split_file = splits_dir / f"{split}.txt"
        if not split_file.exists():
            continue
        for line in split_file.read_text().splitlines():
            line = line.strip()
            if line:
                membership[Path(line).name] = split
    return membership


def convert_annotation(ann: dict, img: dict, class_map: dict[str, int], categories_by_id: dict[int, str]) -> tuple[str | None, list[str]]:
    issues: list[str] = []
    class_name = categories_by_id.get(ann["category_id"])
    if class_name not in class_map:
        return None, [f"unknown_class:{class_name}"]

    x, y, w, h = ann["bbox"]
    img_w, img_h = img["width"], img["height"]
    if w <= 0 or h <= 0:
        return None, ["non_positive_box"]
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
        issues.append("out_of_range_box")
    if w < 5 or h < 5:
        issues.append("tiny_box_px")

    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    class_idx = class_map[class_name]
    return f"{class_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}", issues


def main() -> None:
    args = parse_args()

    with args.cvat_export.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    class_map = load_class_map(args.data_config)
    split_membership = load_split_membership(args.splits)
    source_dir = args.images_dir or args.cvat_export.parent

    images_by_id = {img["id"]: img for img in coco["images"]}
    categories_by_id = {c["id"]: c["name"] for c in coco["categories"]}
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    for split in SPLITS:
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    report_rows = []
    for img in images_by_id.values():
        basename = Path(img["file_name"]).name
        split = split_membership.get(basename)
        if split is None:
            report_rows.append({"image": basename, "status": "skipped_no_split_assignment", "split": "", "num_boxes": 0, "issues": ""})
            continue

        label_lines: list[str] = []
        all_issues: list[str] = []
        for ann in annotations_by_image.get(img["id"], []):
            line, issues = convert_annotation(ann, img, class_map, categories_by_id)
            all_issues.extend(issues)
            if line is not None:
                label_lines.append(line)

        candidate = source_dir / basename
        if not candidate.exists():
            found = next(Path(source_dir).rglob(basename), None)
            candidate = found if found is not None else candidate
        if not candidate.exists():
            report_rows.append({"image": basename, "status": "error_source_image_not_found", "split": split, "num_boxes": 0, "issues": ""})
            continue

        shutil.copy2(candidate, args.output / "images" / split / basename)
        label_path = args.output / "labels" / split / f"{Path(basename).stem}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

        status = "converted" if label_lines else "converted_negative_image"
        report_rows.append({
            "image": basename, "status": status, "split": split,
            "num_boxes": len(label_lines), "issues": ";".join(all_issues),
        })

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(args.report, index=False)

    converted = sum(1 for r in report_rows if r["status"].startswith("converted"))
    print(f"Converted {converted}/{len(images_by_id)} images.")
    for status in ("skipped_no_split_assignment", "error_source_image_not_found"):
        n = sum(1 for r in report_rows if r["status"] == status)
        if n:
            print(f"  WARNING {status}: {n}", file=sys.stderr)
    print(f"Report -> {args.report}")


if __name__ == "__main__":
    main()
