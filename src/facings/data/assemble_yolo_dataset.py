"""Assemble a YOLO dataset from a CVAT/COCO export OR a pseudo-label directory.

Generalizes what used to be convert_cvat_to_yolo.py (still available as a
thin alias, see below) to also accept the flat {images,labels}/classes.txt
directories generate_pseudo_labels.py produces -- both modes share the same
split-assignment and copy logic, so keeping them in one script means that
logic can't drift between a human-corrected round and a self-labeled one.

Maps class names to indices defined in --data-config, assigns each image to
a split from --splits (data/splits/{train,val,test}.txt, matched by
filename), and reports unknown classes / out-of-range / tiny boxes (COCO
mode) or missing label files (yolo_labels mode).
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
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="COCO/CVAT export .json, or a directory with images/, labels/, classes.txt")
    parser.add_argument("--source-format", choices=["coco", "yolo_labels"], default=None, help="Inferred from --source if omitted.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--images-dir", type=Path, default=None,
        help="Where to find source image files. Defaults to the export's directory (coco) or --source/images (yolo_labels).",
    )
    parser.add_argument("--report", type=Path, default=Path("runs/reports/assemble_yolo_dataset_summary.csv"))
    parser.add_argument(
        "--clean", action=argparse.BooleanOptionalAction, default=True,
        help="Wipe --output/{images,labels}/{train,val,test} before writing, so a re-run from a "
        "regenerated round doesn't leave stale files from an older round mixed in.",
    )
    return parser.parse_args()


def infer_source_format(source: Path) -> str:
    if source.is_file() and source.suffix.lower() == ".json":
        return "coco"
    if source.is_dir():
        return "yolo_labels"
    raise ValueError(f"Cannot infer --source-format from {source} (not a .json file or a directory); pass it explicitly.")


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


def clean_output(output: Path) -> None:
    for kind in ("images", "labels"):
        for split in SPLITS:
            split_dir = output / kind / split
            if split_dir.exists():
                shutil.rmtree(split_dir)


def ensure_output_dirs(output: Path) -> None:
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def convert_coco_annotation(ann: dict, img: dict, class_map: dict[str, int], categories_by_id: dict[int, str]) -> tuple[str | None, list[str]]:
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


def find_source_image(basename: str, source_dir: Path) -> Path | None:
    candidate = source_dir / basename
    if candidate.exists():
        return candidate
    found = next(Path(source_dir).rglob(basename), None)
    return found


def assemble_from_coco(args: argparse.Namespace) -> list[dict]:
    with args.source.open("r", encoding="utf-8") as f:
        coco = json.load(f)
    class_map = load_class_map(args.data_config)
    split_membership = load_split_membership(args.splits)
    source_dir = args.images_dir or args.source.parent

    images_by_id = {img["id"]: img for img in coco["images"]}
    categories_by_id = {c["id"]: c["name"] for c in coco["categories"]}
    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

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
            line, issues = convert_coco_annotation(ann, img, class_map, categories_by_id)
            all_issues.extend(issues)
            if line is not None:
                label_lines.append(line)

        source_image = find_source_image(basename, source_dir)
        if source_image is None:
            report_rows.append({"image": basename, "status": "error_source_image_not_found", "split": split, "num_boxes": 0, "issues": ""})
            continue

        shutil.copy2(source_image, args.output / "images" / split / basename)
        label_path = args.output / "labels" / split / f"{Path(basename).stem}.txt"
        label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

        status = "converted" if label_lines else "converted_negative_image"
        report_rows.append({
            "image": basename, "status": status, "split": split,
            "num_boxes": len(label_lines), "issues": ";".join(all_issues),
        })

    return report_rows


def assemble_from_yolo_labels(args: argparse.Namespace) -> list[dict]:
    images_dir = args.images_dir or args.source / "images"
    labels_dir = args.source / "labels"
    split_membership = load_split_membership(args.splits)

    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    report_rows = []
    for image_path in image_paths:
        basename = image_path.name
        split = split_membership.get(basename)
        if split is None:
            report_rows.append({"image": basename, "status": "skipped_no_split_assignment", "split": "", "num_boxes": 0, "issues": ""})
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            report_rows.append({"image": basename, "status": "error_label_not_found", "split": split, "num_boxes": 0, "issues": ""})
            continue

        label_lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        shutil.copy2(image_path, args.output / "images" / split / basename)
        dest_label_path = args.output / "labels" / split / f"{image_path.stem}.txt"
        dest_label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

        status = "converted" if label_lines else "converted_negative_image"
        report_rows.append({
            "image": basename, "status": status, "split": split,
            "num_boxes": len(label_lines), "issues": "",
        })

    return report_rows


def main() -> None:
    args = parse_args()
    source_format = args.source_format or infer_source_format(args.source)

    if args.clean:
        clean_output(args.output)
    ensure_output_dirs(args.output)

    if source_format == "coco":
        report_rows = assemble_from_coco(args)
    else:
        report_rows = assemble_from_yolo_labels(args)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(args.report, index=False)

    converted = sum(1 for r in report_rows if r["status"].startswith("converted"))
    print(f"[{source_format}] Converted {converted}/{len(report_rows)} images.")
    for status in ("skipped_no_split_assignment", "error_source_image_not_found", "error_label_not_found"):
        n = sum(1 for r in report_rows if r["status"] == status)
        if n:
            print(f"  WARNING {status}: {n}", file=sys.stderr)
    print(f"Report -> {args.report}")


if __name__ == "__main__":
    main()
