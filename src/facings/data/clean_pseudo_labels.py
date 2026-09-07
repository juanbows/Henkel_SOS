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

Where the reviewed boxes come from: each crop file is an exact sub-rectangle of
its source photo (crop_detections.py saves `crop_box(...)` with no padding), so
template matching recovers its coordinates exactly. The obvious alternative --
re-running the detector at the crop conf/imgsz and trusting `box_id` as an index
into its detection list -- silently breaks the moment the active detector is not
the one that cut the crops, because a different model returns a different list
and box 12 stops meaning the same box. Template matching has no such dependency.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

SPLITS = ("train", "val", "test")
# (labels csv, directory holding the crop jpgs it refers to)
LABEL_SOURCES = [
    (Path("data/interim/crops/claude_labels.csv"), Path("data/interim/crops/pending")),
    (Path("data/interim/crops/claude_labels_batch2.csv"), Path("data/interim/crops/nuevos_crops")),
]
DEFAULT_FP_BOXES = Path("data/interim/crops/false_positive_boxes.csv")
# Below this normalized-correlation peak the crop was not confidently located in
# the photo; skipped and reported rather than deleting labels at a guessed spot.
MIN_MATCH_SCORE = 0.6
# Template matching runs on a downscaled copy: exact enough for IoU>=0.5 matching
# and orders of magnitude cheaper than correlating full 4000px photos.
MATCH_MAX_SIDE = 1200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--iou", type=float, default=0.5, help="IoU above which a label box counts as the same box as a reviewed false positive")
    parser.add_argument("--fp-boxes", type=Path, default=DEFAULT_FP_BOXES, help="Cache of located false-positive boxes; built on first run.")
    parser.add_argument("--rebuild-fp-boxes", action="store_true", help="Re-locate every reviewed crop instead of reusing the cache.")
    parser.add_argument("--report", type=Path, default=Path("runs/reports/clean_pseudo_labels_summary.csv"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_false_positive_crops() -> list[dict]:
    """One row per crop a human marked as not-a-product, with its jpg path."""
    rows = []
    for labels_path, crops_dir in LABEL_SOURCES:
        if not labels_path.exists():
            continue
        for row in pd.read_csv(labels_path, dtype=str).to_dict("records"):
            if row.get("is_product") != "False":
                continue
            crop_path = crops_dir / row["filename"]
            if crop_path.exists():
                rows.append({"image_id": row["image_id"], "box_id": int(row["box_id"]), "crop_path": crop_path})
    return rows


def locate_crop(photo_path: Path, crop_path: Path) -> tuple[float, tuple[float, float, float, float]] | None:
    """Find `crop` inside `photo` and return (score, normalized xyxy corners)."""
    import cv2

    photo = cv2.imread(str(photo_path), cv2.IMREAD_GRAYSCALE)
    crop = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if photo is None or crop is None:
        return None

    H, W = photo.shape
    ch, cw = crop.shape
    scale = min(1.0, MATCH_MAX_SIDE / max(H, W))
    if scale < 1.0:
        photo_s = cv2.resize(photo, (max(1, int(W * scale)), max(1, int(H * scale))), interpolation=cv2.INTER_AREA)
        crop_s = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
    else:
        photo_s, crop_s = photo, crop

    # A template must fit inside the image it is searched in; tiny crops also
    # carry too little texture to localize, so both cases fall back to no match.
    if crop_s.shape[0] < 4 or crop_s.shape[1] < 4 or crop_s.shape[0] > photo_s.shape[0] or crop_s.shape[1] > photo_s.shape[1]:
        return None

    result = cv2.matchTemplate(photo_s, crop_s, cv2.TM_CCOEFF_NORMED)
    _, score, _, max_loc = cv2.minMaxLoc(result)
    x, y = max_loc[0] / photo_s.shape[1], max_loc[1] / photo_s.shape[0]
    return float(score), (x, y, x + cw / W, y + ch / H)


def build_fp_boxes(photos_dir: Path, cache_path: Path) -> pd.DataFrame:
    crops = load_false_positive_crops()
    print(f"Localizando {len(crops)} crops revisados como falso positivo...")
    rows = []
    for i, c in enumerate(crops, 1):
        photo_path = photos_dir / f"{c['image_id']}.jpg"
        located = locate_crop(photo_path, c["crop_path"]) if photo_path.exists() else None
        if located is None:
            rows.append({"image_id": c["image_id"], "box_id": c["box_id"], "score": 0.0,
                         "x1": "", "y1": "", "x2": "", "y2": ""})
        else:
            score, (x1, y1, x2, y2) = located
            rows.append({"image_id": c["image_id"], "box_id": c["box_id"], "score": round(score, 4),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if i % 25 == 0:
            print(f"  {i}/{len(crops)}")

    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    good = (df["score"] >= MIN_MATCH_SCORE).sum()
    print(f"{good}/{len(df)} localizados con score >= {MIN_MATCH_SCORE} -> {cache_path}")
    return df


def load_fp_boxes(photos_dir: Path, cache_path: Path, rebuild: bool) -> dict[str, list[tuple[float, float, float, float]]]:
    if rebuild or not cache_path.exists():
        df = build_fp_boxes(photos_dir, cache_path)
    else:
        df = pd.read_csv(cache_path)
        print(f"Cajas de falsos positivos desde cache: {cache_path}")

    boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for row in df.to_dict("records"):
        if float(row.get("score") or 0) < MIN_MATCH_SCORE:
            continue
        boxes[row["image_id"]].append((float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])))
    return boxes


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

    fp_boxes = load_fp_boxes(args.photos, args.fp_boxes, args.rebuild_fp_boxes)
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
