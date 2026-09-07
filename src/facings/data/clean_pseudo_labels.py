"""Strip known false positives out of the detector's pseudo-label training set.

The detector is trained on its own pseudo-labels, so every false positive it
makes gets fed back as a positive "producto" example -- it is literally taught
that cardboard boxes, price tags and instruction cards are products. Claude's
manual crop review marked 180 of those boxes as `is_product=False`; this removes
the matching label lines so the next training round sees those regions as
background instead.

Matching is geometric (IoU): the reviewed crops were cut at conf=0.6 while the
training labels were pseudo-labeled at conf=0.12, so box ids do not line up
between the two -- but the boxes themselves do. The reviewed boxes come from
locate_reviewed_crops.py, which recovers their exact coordinates by template
matching and therefore does not care which model cut the crops.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from facings.data import locate_reviewed_crops

SPLITS = ("train", "val", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--photos", type=Path, default=locate_reviewed_crops.DEFAULT_PHOTOS)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU above which a label box counts as the same box as a reviewed false positive")
    parser.add_argument("--reviewed-boxes", type=Path, default=locate_reviewed_crops.DEFAULT_OUTPUT)
    parser.add_argument("--rebuild-reviewed-boxes", action="store_true", help="Re-locate every reviewed crop instead of reusing the cache.")
    parser.add_argument("--report", type=Path, default=Path("runs/reports/clean_pseudo_labels_summary.csv"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def to_corners(cx: float, cy: float, w: float, h: float) -> tuple[float, float, float, float]:
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def false_positive_boxes(photos: Path, cache: Path, rebuild: bool) -> dict[str, list[tuple[float, float, float, float]]]:
    reviewed = locate_reviewed_crops.load(photos, cache, rebuild)
    fps = reviewed[~reviewed["is_product"].astype(bool)]
    boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for row in fps.to_dict("records"):
        boxes[row["image_id"]].append((float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])))
    return boxes


def find_label_file(dataset: Path, stem: str) -> Path | None:
    for split in SPLITS:
        candidate = dataset / "labels" / split / f"{stem}.txt"
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    args = parse_args()

    fp_boxes = false_positive_boxes(args.photos, args.reviewed_boxes, args.rebuild_reviewed_boxes)
    print(f"{sum(len(v) for v in fp_boxes.values())} falsos positivos ubicados en {len(fp_boxes)} fotos")

    rows = []
    total_removed = 0
    for image_id, boxes in sorted(fp_boxes.items()):
        label_path = find_label_file(args.dataset, image_id)
        if label_path is None:
            rows.append({"image_id": image_id, "status": "skipped_not_in_dataset", "reviewed_fps": len(boxes), "removed": 0})
            continue

        kept_lines, removed = [], 0
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            box = to_corners(*(float(v) for v in parts[1:5]))
            if any(iou(box, fp) >= args.iou for fp in boxes):
                removed += 1
            else:
                kept_lines.append(line)

        if removed and not args.dry_run:
            label_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
        total_removed += removed
        status = "cleaned" if removed else "no_matching_labels"
        rows.append({"image_id": image_id, "status": status, "reviewed_fps": len(boxes), "removed": removed})

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "status", "reviewed_fps", "removed"])
        writer.writeheader()
        writer.writerows(rows)

    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}{total_removed} cajas de entrenamiento eliminadas en {sum(1 for r in rows if r['removed'])} fotos")
    for status in ("skipped_not_in_dataset", "no_matching_labels"):
        n = sum(1 for r in rows if r["status"] == status)
        if n:
            print(f"  {status}: {n} fotos")
    print(f"Reporte -> {args.report}")


if __name__ == "__main__":
    main()
