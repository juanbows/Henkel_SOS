"""Strip known false positives out of the detector's pseudo-label training set.

The detector is trained on its own pseudo-labels, so every false positive it
makes gets fed back as a positive "producto" example -- it is literally taught
that cardboard boxes, price tags and instruction cards are products. Claude's
manual crop review (claude_labels.csv / claude_labels_batch2.csv) marked 180 of
those boxes as `is_product=False`; this removes the matching label lines so the
next training round sees those regions as background instead.

Matching is geometric (IoU): the reviewed crops were cut at conf=0.6 while the
training labels were pseudo-labeled at conf=0.12, so box ids do not line up
between the two -- but the boxes themselves do.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
LABEL_SOURCES = [
    Path("data/interim/crops/claude_labels.csv"),
    Path("data/interim/crops/claude_labels_batch2.csv"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--crop-conf", type=float, default=0.6, help="conf the reviewed crops were cut at (crop_detections.py --conf)")
    parser.add_argument("--imgsz", type=int, default=1280, help="imgsz the reviewed crops were cut at")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU above which a label box counts as the same box as a reviewed false positive")
    parser.add_argument("--report", type=Path, default=Path("runs/reports/clean_pseudo_labels_summary.csv"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_false_positive_ids() -> dict[str, set[int]]:
    """{image_id: {box_id, ...}} for every crop a human marked as not-a-product."""
    fps: dict[str, set[int]] = defaultdict(set)
    for path in LABEL_SOURCES:
        if not path.exists():
            continue
        for row in pd.read_csv(path, dtype=str).to_dict("records"):
            if row.get("is_product") == "False":
                fps[row["image_id"]].add(int(row["box_id"]))
    return fps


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


def find_label_file(dataset: Path, stem: str) -> Path | None:
    for split in SPLITS:
        candidate = dataset / "labels" / split / f"{stem}.txt"
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    args = parse_args()

    from facings.detection import model_registry
    from facings.detection.inference_service import decode_upload, load_detector, run_inference

    fps_by_image = load_false_positive_ids()
    print(f"{sum(len(v) for v in fps_by_image.values())} falsos positivos revisados en {len(fps_by_image)} fotos")

    weights = model_registry.get_active_weights("detector")
    model = load_detector(weights)

    rows = []
    total_removed = 0
    for image_id, fp_ids in sorted(fps_by_image.items()):
        label_path = find_label_file(args.dataset, image_id)
        photo = args.photos / f"{image_id}.jpg"
        if label_path is None or not photo.exists():
            rows.append({"image_id": image_id, "status": "skipped_not_in_dataset", "reviewed_fps": len(fp_ids), "removed": 0})
            continue

        image = decode_upload(photo.read_bytes())
        dets = run_inference(model, image, imgsz=args.imgsz, conf=args.crop_conf, weights_path=weights)["detections"]
        fp_boxes = [to_corners(*d["bbox_normalized_cxcywh"]) for d in dets if d["id"] in fp_ids]
        if not fp_boxes:
            rows.append({"image_id": image_id, "status": "no_matching_detections", "reviewed_fps": len(fp_ids), "removed": 0})
            continue

        kept_lines, removed = [], 0
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            box = to_corners(*(float(v) for v in parts[1:5]))
            if any(iou(box, fp) >= args.iou for fp in fp_boxes):
                removed += 1
            else:
                kept_lines.append(line)

        if removed and not args.dry_run:
            label_path.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
        total_removed += removed
        rows.append({"image_id": image_id, "status": "cleaned", "reviewed_fps": len(fp_ids), "removed": removed})

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "status", "reviewed_fps", "removed"])
        writer.writeheader()
        writer.writerows(rows)

    prefix = "[dry-run] " if args.dry_run else ""
    print(f"{prefix}{total_removed} cajas de entrenamiento eliminadas en {sum(1 for r in rows if r['removed'])} fotos")
    for status in ("skipped_not_in_dataset", "no_matching_detections"):
        n = sum(1 for r in rows if r["status"] == status)
        if n:
            print(f"  {status}: {n} fotos")
    print(f"Reporte -> {args.report}")


if __name__ == "__main__":
    main()
